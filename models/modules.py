import math

import torch
import torch.nn as nn


class NonHalfParameter(nn.Parameter):
    def half(self):
        return self


class NonHalfLayerNorm(nn.LayerNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, device=None):
        super().__init__(normalized_shape, eps, elementwise_affine, bias, device, dtype=torch.float32)
        if self.weight is not None:
            self.weight = NonHalfParameter(self.weight)
        if self.bias is not None:
            self.bias = NonHalfParameter(self.bias)

    def forward(self, input: torch.Tensor):
        return super().forward(input.type(torch.float32)).type(input.dtype)


class HALDLoRA(nn.Module):
    """HARA module: LoRA with a diagonal gating vector D between A and B.

    output = (x @ A) * D @ B * (alpha / r)

    Head batches: A, B, D all train.
    Tail batches: A, B train; D is skipped by the optimizer (see Trainer.mask_hald_d_grad).
    """
    def __init__(self, in_dim, bottle_dim, out_dim=None, alpha=1.0,
                 dropout_rank=0.0, dropout_inout=0.0, dtype=None, device=None):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.A = nn.Parameter(torch.zeros(in_dim, bottle_dim, dtype=dtype, device=device))
        self.D = nn.Parameter(torch.zeros(bottle_dim, dtype=dtype, device=device))
        self.B = nn.Parameter(torch.zeros(bottle_dim, out_dim, dtype=dtype, device=device))
        self.scale = alpha / bottle_dim
        self.dropout_rank = nn.Dropout(p=dropout_rank) if dropout_rank > 0.0 else nn.Identity()
        self._dropout_inout = dropout_inout  # float; mask generated per-forward during training
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # B is stored [r, out]; init with fan_in=r (the bottleneck).
        # kaiming_uniform_(a=sqrt(5)) with fan_in=N gives exactly U(-1/sqrt(N), 1/sqrt(N)).
        bound = 1.0 / math.sqrt(bottle_dim)
        nn.init.uniform_(self.B, -bound, bound)

    def forward(self, x):
        A, B = self.A, self.B
        if self.training and self._dropout_inout > 0.0:
            p = self._dropout_inout
            m_in  = (torch.rand(A.shape[0], device=x.device) > p).to(A.dtype) / (1.0 - p)
            m_out = (torch.rand(B.shape[1], device=x.device) > p).to(B.dtype) / (1.0 - p)
            A = m_in[:, None] * A
            B = B * m_out[None, :]
        z = (x @ A) * self.D
        z = self.dropout_rank(z)
        return z @ B * self.scale


def svd_init_hald_lora(module: "HALDLoRA", W_in_out: torch.Tensor, scale: float = 0.0):
    """Initialize HALDLoRA A/D/B from the pretrained weight via SVD.

    W_in_out: [in_dim, out_dim] — Linear.weight.T (or QKV slice transposed).
    A = U_r, D = S_r * scale, B = Vh[:r, :]
    """
    with torch.no_grad():
        r = module.A.shape[1]
        # CPU + float32 to avoid cuSOLVER errors and keep numerical precision
        W_cpu = W_in_out.float().cpu()
        U, S, Vh = torch.linalg.svd(W_cpu, full_matrices=False)
        dev = module.A.device
        U, S, Vh = U.to(dev), S.to(dev), Vh.to(dev)
        module.A.copy_(U[:, :r].to(module.A.dtype))
        module.D.copy_((S[:r] * scale).to(module.D.dtype))
        module.B.copy_(Vh[:r, :].to(module.B.dtype))
