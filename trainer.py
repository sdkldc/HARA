import os
import re
import sys
import time
import datetime
import math
import random
from collections import OrderedDict
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from clip import clip

from models import PEFT_Model
import datasets

from utils.evaluator import Evaluator
from utils.losses import LogitAdjustedLoss
from utils.meter import AverageMeter
from utils.transforms import MinimalistRandomResizedCrop


class GroupBatchSampler:
    """Yields homogeneous batches of either head or tail samples.

    Batches are shuffled across groups each epoch, but every batch contains
    only one group, so the D update rule in Trainer.train() is applied to a
    clean head-only or tail-only batch.
    """
    def __init__(self, labels, cls_to_group, batch_size):
        self.batch_size = batch_size
        self.group_indices = {}
        for i, y in enumerate(labels):
            g = cls_to_group[int(y)]
            self.group_indices.setdefault(g, []).append(i)

    def __iter__(self):
        all_batches = []
        for group, indices in self.group_indices.items():
            idx = indices[:]
            random.shuffle(idx)
            for i in range(0, len(idx), self.batch_size):
                all_batches.append(idx[i:i + self.batch_size])
        random.shuffle(all_batches)
        yield from all_batches

    def __len__(self):
        return sum(
            math.ceil(len(v) / self.batch_size)
            for v in self.group_indices.values()
        )


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg

        if not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            torch.cuda.set_device(cfg.gpu)
            self.device = torch.device("cuda:{}".format(cfg.gpu))

        self.build_model()
        self.build_data()
        self.build_criterion()
        self.build_tuner()
        if not cfg.test_only:
            self.build_optimizer()

    def build_model(self):
        cfg = self.cfg
        print("Building model")

        if not cfg.backbone.startswith("CLIP-"):
            raise ValueError("Only CLIP backbones are supported.")
        backbone = cfg.backbone[5:]
        print(f"Loading CLIP (backbone: {backbone})")
        model, preprocess = clip.load(backbone, device=self.device)
        # Fill resolution/mean/std from CLIP's built-in preprocess if not set in config
        for t in preprocess.transforms:
            if isinstance(t, transforms.CenterCrop) and cfg.resolution is None:
                cfg.resolution = t.size if isinstance(t.size, int) else t.size[0]
            if isinstance(t, transforms.Normalize):
                if cfg.mean is None:
                    cfg.mean = list(t.mean)
                if cfg.std is None:
                    cfg.std = list(t.std)

        self.model = PEFT_Model(model).to(self.device)
        self.model.float()  # training runs in AMP

        model_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model params: {model_params}")

    def build_data(self):
        cfg = self.cfg
        resolution = cfg.resolution
        mean = cfg.mean
        std = cfg.std

        print("Building data")

        # Minimalist data augmentation (MDA)
        transform_train = transforms.Compose([
            MinimalistRandomResizedCrop(resolution, cfg.num_epochs, sched_func=cfg.mda_func, interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        # Test-time ensembling (TTE): five crops of the expanded image
        transform_test = transforms.Compose([
            transforms.Resize(resolution + cfg.expand, interpolation=InterpolationMode.BICUBIC),
            transforms.FiveCrop(resolution),
            transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
            transforms.Normalize(mean, std),
        ])

        train_dataset = getattr(datasets, cfg.dataset)(cfg.root, split="train", transform=transform_train)
        test_dataset = getattr(datasets, cfg.dataset)(cfg.root, split="test", transform=transform_test)

        self.num_classes = train_dataset.num_classes
        self.cls_num_list = train_dataset.cls_num_list
        self.classnames = train_dataset.classnames

        # Evaluation groups (fixed): many > 100, 20 <= med <= 100, few < 20
        self.many_classes = (torch.tensor(self.cls_num_list) > 100).nonzero().squeeze()
        self.med_classes = ((torch.tensor(self.cls_num_list) >= 20) & (torch.tensor(self.cls_num_list) <= 100)).nonzero().squeeze()
        self.few_classes = (torch.tensor(self.cls_num_list) < 20).nonzero().squeeze()

        # Training groups for HARA: tail if fewer samples than group_train_tail_threshold
        self.cls_to_group = {
            c: ("tail" if n < cfg.group_train_tail_threshold else "head")
            for c, n in enumerate(self.cls_num_list)
        }

        group_sampler = GroupBatchSampler(
            train_dataset.labels, self.cls_to_group, cfg.batch_size
        )
        self.train_loader = DataLoader(
            train_dataset, batch_sampler=group_sampler,
            num_workers=cfg.num_workers, pin_memory=True
        )

        self.test_loader = DataLoader(test_dataset,
            batch_size=64, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        print("Total training points:", sum(self.cls_num_list))
        print("Class frequencies:", self.cls_num_list)

    def build_criterion(self):
        cls_num_list = torch.Tensor(self.cls_num_list).to(self.device)
        self.criterion = LogitAdjustedLoss(cls_num_list=cls_num_list)

    def build_tuner(self):
        cfg = self.cfg
        _cfg = cfg.v
        _encoder = self.model.image_encoder

        print("Building tuner")

        self.template = "a photo of a {}."
        print("Use template '{}' for prompt generation.".format(self.template))

        n_layers = len(_encoder.blocks)
        layers = _cfg.hald_lora_layers
        if layers is None:
            layers = list(range(n_layers))
        elif isinstance(layers, int):
            layers = list(range(n_layers - layers, n_layers))
        else:
            layers = eval(layers)

        bottle_dim = _cfg.lora_dim or 2 ** max(0, int(math.log2(self.num_classes / (len(layers) * 4))))
        alpha = _cfg.lora_alpha
        targets = list(_cfg.hald_lora_targets)
        print("Add HALD-LoRA with bottle dimension {} (alpha={}) to layers {} targets {} init={} dropout_rank={} dropout_inout={}.".format(
            bottle_dim, alpha, layers, targets, _cfg.hald_lora_init, _cfg.hald_lora_dropout_rank, _cfg.hald_lora_dropout_inout))
        _encoder.add_hald_lora(layers=layers, bottle_dim=bottle_dim, alpha=alpha, targets=targets,
                               init=_cfg.hald_lora_init, svd_scale=_cfg.hald_lora_svd_scale,
                               dropout_rank=_cfg.hald_lora_dropout_rank, dropout_inout=_cfg.hald_lora_dropout_inout)

        print("Add classifier on top of the vision model.")
        self.model.add_classifier(cfg.classifier, self.num_classes, scale=cfg.classifier_scale)

        if not cfg.test_only:
            print("Using semantic-aware initialization.")
            with torch.no_grad():
                class_features = self.compute_class_features(self.generate_class_prompts())
            self.model.init_classifier_weight(class_features)
            torch.cuda.empty_cache()

        self.tuner = self.model.tuner

        # print parameters (deduplicated across layers)
        tuned_params = sum(p.numel() for p in self.tuner.parameters())
        print(f"Tuned params: {tuned_params}")
        seen = {}
        for name, param in self.tuner.named_parameters():
            key = re.sub(r"\.blocks\.\d+\.", ".blocks.*.", name)
            if key not in seen:
                seen[key] = {"numel": param.numel(), "count": 1}
            else:
                seen[key]["count"] += 1
        for key, info in seen.items():
            suffix = f" ×{info['count']}" if info["count"] > 1 else ""
            print(f"├─{key}: {info['numel']}{suffix}")

    def build_optimizer(self):
        cfg = self.cfg

        print("Turning off gradients in the model.")
        for param in self.model.parameters():
            param.requires_grad_(False)
        print("Turning on gradients in the tuner.")
        for param in self.tuner.parameters():
            param.requires_grad_(True)

        # Parameter groups: A/B, D, classifier
        self.hald_d_params = [
            p for n, p in self.tuner.named_parameters() if n.endswith(".D")
        ]
        cls_params = [
            p for n, p in self.tuner.named_parameters() if n.startswith("classifier.")
        ]
        d_ids = {id(p) for p in self.hald_d_params}
        cls_ids = {id(p) for p in cls_params}
        ab_params = [
            p for p in self.tuner.parameters()
            if id(p) not in d_ids and id(p) not in cls_ids
        ]

        param_groups = [
            {"params": ab_params, "lr": cfg.lr, "weight_decay": cfg.wd_lora},
            {"params": self.hald_d_params, "lr": cfg.lr, "weight_decay": cfg.wd_diag},
            {"params": cls_params, "lr": cfg.classifier_lr, "weight_decay": cfg.wd_cls},
        ]
        print(f"[info] HALD-LoRA A,B params (n_params={sum(p.numel() for p in ab_params)}, lr={cfg.lr}, weight_decay={cfg.wd_lora})")
        print(f"[info] HALD-LoRA D params (n_params={sum(p.numel() for p in self.hald_d_params)}, lr={cfg.lr}, weight_decay={cfg.wd_diag})")
        print(f"[info] Classifier params (n_params={sum(p.numel() for p in cls_params)}, lr={cfg.classifier_lr}, weight_decay={cfg.wd_cls})")

        self.optim = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.optim.zero_grad()
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, cfg.num_epochs)
        self.scaler = torch.GradScaler("cuda")

    def mask_hald_d_grad(self):
        """Tail batch: drop D's gradient so the optimizer skips D entirely
        (no AdamW moment or weight-decay update). A, B and the classifier still update."""
        for p in self.hald_d_params:
            p.grad = None

    def generate_class_prompts(self):
        prompts = [self.template.format(name.replace("_", " ")) for name in self.classnames]
        prompts = clip.tokenize(prompts)  # [n_cls, seq_len]
        prompts = prompts.to(self.device)
        return prompts

    def compute_class_features(self, prompts):
        if len(prompts) <= 1000:
            class_features = self.model.text_encoder(prompts)
        else:
            # CUDA out of memory
            prompt_splits = torch.split(prompts, 1000)
            class_features = torch.cat([self.model.text_encoder(x) for x in prompt_splits])
        return class_features

    def train(self):
        cfg = self.cfg

        # Initialize average meters
        batch_time = AverageMeter()
        loss_meter = AverageMeter(ema=True)
        acc_meter = AverageMeter(ema=True)
        cls_meters = [AverageMeter(ema=True) for _ in range(self.num_classes)]

        print("Start training")
        # Record the starting time (for computing the elapsed time)
        time_start = time.time()

        num_epochs = cfg.num_epochs
        for epoch_idx in range(num_epochs):
            self.tuner.train()
            end = time.time()

            num_batches = len(self.train_loader)
            for batch_idx, (image, label) in enumerate(self.train_loader):
                image = image.to(self.device)
                label = label.to(self.device)

                # Every batch is homogeneous (GroupBatchSampler), so the first label decides the group.
                batch_type = self.cls_to_group[label[0].item()]

                with torch.autocast(device_type="cuda"):
                    logit = self.model(image)
                    loss = self.criterion(logit, label)
                self.scaler.scale(loss).backward()

                # Head batch: update A, B, D. Tail batch: update A, B only.
                if batch_type == "tail":
                    self.mask_hald_d_grad()

                if cfg.grad_clip is not None:
                    self.scaler.unscale_(self.optim)
                    nn.utils.clip_grad_norm_(
                        [p for p in self.tuner.parameters() if p.requires_grad],
                        cfg.grad_clip
                    )
                self.scaler.step(self.optim)
                self.scaler.update()
                self.optim.zero_grad()

                with torch.no_grad():
                    pred = logit.argmax(dim=1)
                    correct = pred.eq(label)
                    acc = correct.float().mean().mul_(100.0)

                current_lr = self.optim.param_groups[0]["lr"]
                loss_meter.update(loss.item())
                acc_meter.update(acc.item())
                batch_time.update(time.time() - end)

                for _c, _y in zip(correct, label):
                    cls_meters[_y].update(_c.float().mul_(100.0).item(), n=1)
                cls_accs = [cls_meters[i].avg for i in range(self.num_classes)]

                mean_acc = torch.mean(torch.Tensor(cls_accs))
                many_acc = torch.mean(torch.Tensor(cls_accs)[self.many_classes])
                med_acc = torch.mean(torch.Tensor(cls_accs)[self.med_classes])
                few_acc = torch.mean(torch.Tensor(cls_accs)[self.few_classes])

                meet_freq = (batch_idx + 1) % cfg.print_freq == 0
                only_few_batches = num_batches < cfg.print_freq
                if meet_freq or only_few_batches:
                    nb_remain = 0
                    nb_remain += num_batches - batch_idx - 1
                    nb_remain += (
                        num_epochs - epoch_idx - 1
                    ) * num_batches
                    eta_seconds = batch_time.avg * nb_remain
                    eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                    info = []
                    info += [f"epoch [{epoch_idx + 1}/{num_epochs}]"]
                    info += [f"batch [{batch_idx + 1}/{num_batches}]"]
                    info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                    info += [f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})"]
                    info += [f"acc {acc_meter.val:.2f} ({acc_meter.avg:.2f})"]
                    info += [f"(mean {mean_acc:.2f} many {many_acc:.2f} med {med_acc:.2f} few {few_acc:.2f})"]
                    info += [f"lr {current_lr:.4e}"]
                    info += [f"eta {eta}"]
                    print(" ".join(info))
                    sys.stdout.flush()

                end = time.time()

            self.sched.step()
            for t in self.train_loader.dataset.transform.transforms:
                if isinstance(t, MinimalistRandomResizedCrop):
                    t.step()

        print("Finish training")
        # show elapsed time
        elapsed = round(time.time() - time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Time elapsed: {elapsed}")

        # save model
        self.save_model(cfg.output_dir)

    def test(self):
        cfg = self.cfg
        self.tuner.eval()

        prec = cfg.prec_test
        if prec == "fp16":
            self.model.half()
        elif prec == "fp32":
            self.model.float()
        else:
            raise ValueError

        print(f"Evaluate on the test set")

        evaluator = Evaluator()

        for image, label in tqdm(self.test_loader, ascii=True, desc="Testing"):
            image = image.to(self.device)
            label = label.to(self.device)

            with torch.no_grad():
                # TTE: image is [bsz, ncrops, C, H, W]; average logits over crops
                logit = torch.stack([self.model(x) for x in image.unbind(dim=1)]).mean(dim=0)

            evaluator.process(logit, label)

        evaluator.evaluate(self.many_classes, self.med_classes, self.few_classes)

    def save_model(self, directory):
        tuner_dict = self.tuner.state_dict()
        checkpoint = {
            "tuner": OrderedDict(
                (k[7:] if k.startswith("module.") else k, v) for k, v in tuner_dict.items()
            ),
        }

        save_path = os.path.join(directory, "checkpoint.pth.tar")
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")

    def load_model(self, directory):
        load_path = os.path.join(directory, "checkpoint.pth.tar")

        if not os.path.exists(load_path):
            raise FileNotFoundError('Checkpoint not found at "{}"'.format(load_path))

        checkpoint = torch.load(load_path, map_location=self.device, weights_only=True)
        tuner_dict = checkpoint["tuner"]

        print("Loading weights to from {}".format(load_path))
        self.tuner.load_state_dict(tuner_dict, strict=False)
