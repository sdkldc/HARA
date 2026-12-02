# HARA: Head-Anchored Low-Rank Adaptation for Long-Tailed Learning

Official PyTorch implementation of **HARA**, a parameter-efficient fine-tuning method for long-tailed recognition with CLIP.

## Method

HARA inserts a learnable diagonal gate `D` between the two low-rank factors of LoRA:

```
h = W x + (alpha / r) * B^T ( D ⊙ (A^T x) )
```

- `A` (`d_in × r`), `D` (`r`), `B` (`r × d_out`). `A`, `B` are initialized from the top-`r` SVD of the pretrained weight `W`; `D` starts at zero.
- Classes are split into **head** and **tail** by training-sample count (`group_train_tail_threshold`).
  A group-wise batch sampler builds batches that contain only head or only tail samples.
- **Head batches** update `A`, `B`, `D`. **Tail batches** update `A`, `B` only: the gradient of `D` is dropped,
  so the optimizer skips `D` entirely (no AdamW moment or step update).
  `D` is therefore anchored to the head classes, while the shared subspace `A`, `B` learns from all classes.

| Component | Location |
|---|---|
| HARA module (`A`, `D`, `B`, forward, dropout) | `models/modules.py` → `HALDLoRA` |
| SVD initialization | `models/modules.py` → `svd_init_hald_lora` |
| Injection into CLIP ViT (q/k/v/o, MLP) | `models/models.py` → `add_hald_lora` |
| Head/tail homogeneous batches | `trainer.py` → `GroupBatchSampler` |
| Head-anchored update of `D` | `trainer.py` → `Trainer.mask_hald_d_grad`, `Trainer.train` |
| Optimizer groups (A/B, D, classifier) | `trainer.py` → `Trainer.build_optimizer` |
| Defaults | `utils/config.py` |

The training pipeline (CLIP ViT-B/16 backbone, cosine classifier with semantic initialization, logit-adjusted loss,
minimalist data augmentation, test-time ensembling) follows [LIFT+](https://github.com/shijxcs/LIFT-plus).

## Installation

```sh
conda create -n hara python=3.10 -y && conda activate hara
conda install pytorch torchvision pytorch-cuda -c pytorch -c nvidia
pip install -r requirements.txt
```

All experiments run on a single GPU with 24 GB of memory.

## Datasets

The long-tailed split files for ImageNet-LT and Places-LT are included in `datasets/ImageNet_LT` and `datasets/Places_LT`.
Download the images and set `root` in the config (or pass `root /path/to/dataset` on the command line).

- **CIFAR-100-LT (IR=100):** downloaded automatically to `./data`.
- **ImageNet-LT:** [ImageNet-2012](http://image-net.org/index)

  ```
  /path/to/ImageNet
  ├─ train/n01440764/n01440764_18.JPEG ...
  └─ val/n01440764/ILSVRC2012_val_00000293.JPEG ...
  ```
- **Places-LT:** [Places365](http://places2.csail.mit.edu/download.html)

  ```
  /path/to/places365
  ├─ train/airfield/00000001.jpg ...
  └─ val/airfield/Places365_val_00000435.jpg ...
  ```

## Training and Evaluation

```bash
python main.py --config configs/hald_lora_imagenet.yaml   # ImageNet-LT,  targets q,v,o, r=8
python main.py --config configs/hald_lora_places.yaml     # Places-LT,    target mlp_in, r=8
python main.py --config configs/hald_lora_cifar.yaml      # CIFAR-100-LT, target mlp_in, r=4

# all three in sequence
GPU=0 bash scripts/run_all.sh
```

Any config key can be overridden by trailing `key value` pairs, e.g. `gpu 1 seed 40 root /path/to/ImageNet`.
Logs and the checkpoint are written to `output/<output_dir>/`. Accuracy on the test set is printed at the end of training
(Overall, Many > 100, Medium 20–100, Few < 20 training samples).

Evaluate a saved checkpoint:

```bash
python main.py --config configs/hald_lora_imagenet.yaml test_only True model_dir output/hara/imagenet
```

### Final settings

| Dataset | Targets | r | alpha | Tail threshold | Dropout (rank / in-out) |
|---|---|---:|---:|---:|---|
| ImageNet-LT | q, v, o | 8 | 10 | 20 | 0.2 / 0.2 |
| Places-LT | mlp_in | 8 | 10 | 20 | 0.2 / 0.2 |
| CIFAR-100-LT | mlp_in | 4 | 5 | 15 | 0.2 / 0.2 |

Shared: CLIP ViT-B/16, 15 epochs, batch size 64, AdamW (lr 0.01; weight decay 0.01 for A/B and 0 for D),
classifier lr 1e-4, gradient clipping 1.0, seed 42.

### Results (seed 42, top-1 accuracy %)

| Dataset | Overall | Many | Medium | Few |
|---|---:|---:|---:|---:|
| ImageNet-LT | 78.45 | 81.08 | 76.63 | 77.38 |
| Places-LT | 52.56 | 51.56 | 51.69 | 56.38 |
| CIFAR-100-LT (IR=100) | 84.54 | 88.89 | 82.94 | 81.33 |

Runs are deterministic (`deterministic: True`): the ImageNet-LT result was re-run from this repository
and reproduced the number above exactly on an NVIDIA GPU with 48 GB of memory.
Different GPU models or library versions may change results slightly.

## Acknowledgment

This code is built on [LIFT / LIFT+](https://github.com/shijxcs/LIFT-plus) by Shi et al.
