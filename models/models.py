import torch
import torch.nn as nn
import torch.nn.functional as F

from clip.model import CLIP
from clip.model import VisionTransformer as CLIP_ViT
from clip.model import ResidualAttentionBlock as CLIP_Block

from .modules import *
from .classifiers import *


def create_linear(weight: nn.Parameter, bias: nn.Parameter) -> nn.Linear:
    linear = nn.Linear(weight.shape[1], weight.shape[0])
    linear.weight = weight
    linear.bias = bias
    return linear


def convert_layernorm(ln: nn.LayerNorm) -> NonHalfLayerNorm:
    nonhalf_ln = NonHalfLayerNorm(ln.normalized_shape, ln.eps, ln.elementwise_affine, bias=(ln.bias is not None))
    if ln.weight is not None:
        nonhalf_ln.weight = NonHalfParameter(ln.weight.float())
    if ln.bias is not None:
        nonhalf_ln.bias = NonHalfParameter(ln.bias.float())
    return nonhalf_ln


class PEFT_Attention(nn.Module):
    def __init__(self, in_proj: nn.Linear, out_proj: nn.Linear, num_heads: int, is_causal: bool = False):
        super().__init__()
        self.in_proj = in_proj
        self.out_proj = out_proj
        self.num_heads = num_heads
        self.is_causal = is_causal

        self.tuner = nn.ParameterDict()

    @property
    def embed_dim(self):
        return self.in_proj.weight.shape[1]

    @property
    def head_dim(self):
        return self.embed_dim // self.num_heads

    @property
    def dtype(self):
        return self.in_proj.weight.dtype

    @property
    def device(self):
        return self.in_proj.weight.device

    def add_hald_lora(self, bottle_dim, alpha=1.0, targets=None, init="svd", svd_scale=0.0,
                      dropout_rank=0.0, dropout_inout=0.0):
        D = self.embed_dim
        modules = {}
        for t in [t for t in targets if t in ("q", "k", "v", "o")]:
            m = HALDLoRA(D, bottle_dim, alpha=alpha, dropout_rank=dropout_rank,
                         dropout_inout=dropout_inout, dtype=self.dtype, device=self.device)
            if init == "svd":
                if t == "q":
                    W = self.in_proj.weight[0:D, :].float().T
                elif t == "k":
                    W = self.in_proj.weight[D:2*D, :].float().T
                elif t == "v":
                    W = self.in_proj.weight[2*D:3*D, :].float().T
                else:  # "o"
                    W = self.out_proj.weight.float().T
                svd_init_hald_lora(m, W, scale=svd_scale)
            modules[t] = m
        self.tuner["hald_lora"] = nn.ModuleDict(modules)  # to be optimized

    def forward(self, x: torch.Tensor):
        L, N, D = x.shape
        x_input = x  # saved for q/k/v residuals

        qkv = self.in_proj(x_input)
        q, k, v = qkv.chunk(3, dim=-1)

        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "q"):
            q = q + self.tuner.hald_lora.q(x_input)
        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "k"):
            k = k + self.tuner.hald_lora.k(x_input)
        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "v"):
            v = v + self.tuner.hald_lora.v(x_input)

        q = q.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        x = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x_pre_out = x.transpose(0, 1).reshape(L, N, D)  # saved for o residual

        x = self.out_proj(x_pre_out)

        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "o"):
            x = x + self.tuner.hald_lora.o(x_pre_out)

        return x


class PEFT_MLP(nn.Module):
    def __init__(self, in_proj: nn.Linear, act_layer: nn.Module, out_proj: nn.Linear):
        super().__init__()
        self.in_proj = in_proj
        self.act_layer = act_layer
        self.out_proj = out_proj

        self.tuner = nn.ParameterDict()

    @property
    def embed_dim(self):
        return self.in_proj.weight.shape[1]

    @property
    def mlp_hidden_dim(self):
        return self.in_proj.weight.shape[0]

    @property
    def dtype(self):
        return self.in_proj.weight.dtype

    @property
    def device(self):
        return self.in_proj.weight.device

    def add_hald_lora(self, bottle_dim, alpha=1.0, targets=None, init="svd", svd_scale=0.0,
                      dropout_rank=0.0, dropout_inout=0.0):
        hald_dict = {}
        if "mlp_in" in targets:
            m = HALDLoRA(self.embed_dim, bottle_dim, out_dim=self.mlp_hidden_dim, alpha=alpha,
                         dropout_rank=dropout_rank, dropout_inout=dropout_inout, dtype=self.dtype, device=self.device)
            if init == "svd":
                svd_init_hald_lora(m, self.in_proj.weight.float().T, scale=svd_scale)
            hald_dict["mlp_in"] = m
        if "mlp_out" in targets:
            m = HALDLoRA(self.mlp_hidden_dim, bottle_dim, out_dim=self.embed_dim, alpha=alpha,
                         dropout_rank=dropout_rank, dropout_inout=dropout_inout, dtype=self.dtype, device=self.device)
            if init == "svd":
                svd_init_hald_lora(m, self.out_proj.weight.float().T, scale=svd_scale)
            hald_dict["mlp_out"] = m
        if hald_dict:
            self.tuner["hald_lora"] = nn.ModuleDict(hald_dict)

    def forward(self, x: torch.Tensor):
        identity = x  # saved for mlp_in residual

        x = self.in_proj(identity)
        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "mlp_in"):
            x = x + self.tuner.hald_lora.mlp_in(identity)

        x = self.act_layer(x)
        x_hidden = x  # saved for mlp_out residual

        x = self.out_proj(x_hidden)
        if hasattr(self.tuner, "hald_lora") and hasattr(self.tuner.hald_lora, "mlp_out"):
            x = x + self.tuner.hald_lora.mlp_out(x_hidden)

        return x


class PEFT_Block(nn.Module):
    def __init__(self, block: CLIP_Block, is_causal=False):
        super().__init__()

        self.norm1 = convert_layernorm(block.ln_1)
        self.attn = PEFT_Attention(
            in_proj=create_linear(block.attn.in_proj_weight, block.attn.in_proj_bias),
            out_proj=block.attn.out_proj,
            num_heads=block.attn.num_heads,
            is_causal=is_causal,
        )
        self.norm2 = convert_layernorm(block.ln_2)
        self.mlp = PEFT_MLP(
            in_proj=block.mlp[0],
            act_layer=block.mlp[1],
            out_proj=block.mlp[2],
        )

        self.tuner = nn.ParameterDict({
            "attn": self.attn.tuner,
            "mlp": self.mlp.tuner,
        })

    @property
    def dtype(self):
        return self.attn.dtype

    @property
    def device(self):
        return self.attn.device

    def add_hald_lora(self, bottle_dim, alpha=1.0, targets=None, init="svd", svd_scale=0.0,
                      dropout_rank=0.0, dropout_inout=0.0):
        attn_t = [t for t in targets if t in ("q", "k", "v", "o")]
        mlp_t  = [t for t in targets if t in ("mlp_in", "mlp_out")]
        if attn_t:
            self.attn.add_hald_lora(bottle_dim, alpha, attn_t, init=init, svd_scale=svd_scale,
                                    dropout_rank=dropout_rank, dropout_inout=dropout_inout)
        if mlp_t:
            self.mlp.add_hald_lora(bottle_dim, alpha, mlp_t, init=init, svd_scale=svd_scale,
                                   dropout_rank=dropout_rank, dropout_inout=dropout_inout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PEFT_Transformer(nn.Module):
    def __init__(self, blocks: nn.Sequential, **kwargs):
        super().__init__()

        self.blocks = nn.ModuleList([PEFT_Block(block, **kwargs) for block in blocks])

        self.tuner = nn.ParameterDict({
            "blocks": nn.ModuleList([block.tuner for block in self.blocks])
        })

    @property
    def dtype(self):
        return self.blocks[0].dtype

    @property
    def device(self):
        return self.blocks[0].device

    def add_hald_lora(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_hald_lora(**kwargs)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class PEFT_ViT(PEFT_Transformer):
    def __init__(self, model: CLIP_ViT):
        super().__init__(model.transformer.resblocks)
        self.patch_embedding = model.conv1
        self.class_embedding = model.class_embedding
        self.positional_embedding = model.positional_embedding
        self.norm_pre = convert_layernorm(model.ln_pre)
        self.norm_post = convert_layernorm(model.ln_post)

    @property
    def embed_dim(self):
        return self.patch_embedding.weight.shape[0]

    def forward(self, image):
        x = self.patch_embedding(image.type(self.dtype))  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.type(x.dtype).expand(x.shape[0], 1, -1), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.type(x.dtype)
        x = self.norm_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = super().forward(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.norm_post(x)[:, 0, :]

        return x


class PEFT_Text(PEFT_Transformer):
    """CLIP text encoder (frozen). Used only to initialize the classifier from class names."""
    def __init__(self, model: CLIP):
        super().__init__(model.transformer.resblocks, is_causal=True)
        self.token_embedding = model.token_embedding
        self.positional_embedding = model.positional_embedding
        self.norm_final = convert_layernorm(model.ln_final)

    def forward(self, text):
        """ text: the tokenized text, shape=[batch_size, seq_len=77],
        e.g. [[49406 (sot), 1981, 269, 49407 (eot), 0, 0, ... 0]]
        """
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, seq_len, embed_dim]
        x = x + self.positional_embedding.type(self.dtype)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = super().forward(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.norm_final(x).type(self.dtype)

        # take feature from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]

        return x


class PEFT_Model(nn.Module):
    def __init__(self, model: CLIP):
        super().__init__()

        if not (isinstance(model, CLIP) and isinstance(model.visual, CLIP_ViT)):
            raise TypeError("Only CLIP ViT backbones are supported.")

        self.image_encoder = PEFT_ViT(model.visual)
        self.image_proj = model.visual.proj
        self.text_encoder = PEFT_Text(model)
        self.text_proj = model.text_projection

        self.tuner = nn.ParameterDict({
            "image_encoder": self.image_encoder.tuner,
            "text_encoder": self.text_encoder.tuner,
        })

    @property
    def dtype(self):
        return self.image_encoder.dtype

    @property
    def device(self):
        return self.image_encoder.device

    def add_classifier(self, classifier_type, num_classes, **kwargs):
        classifier = eval(classifier_type)(self.image_encoder.embed_dim, num_classes, dtype=self.dtype, device=self.device, **kwargs)
        self.tuner["classifier"] = classifier  # to be optimized

    def init_classifier_weight(self, text_features):
        """Semantic initialization: project CLIP text features of class names into the image feature space."""
        class_features = F.normalize(text_features @ self.text_proj.data)
        class_features = F.normalize(class_features @ self.image_proj.data.t())
        self.tuner.classifier.weight.data = class_features

    def forward(self, image):
        image_feature = self.image_encoder(image)
        return self.tuner.classifier(image_feature)
