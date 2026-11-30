from yacs.config import CfgNode as CN

_C = CN()

_C.dataset = None  # "ImageNet_LT" / "Places_LT" / "CIFAR100_IR100".
_C.root = None  # Directory where datasets are stored.
_C.backbone = "CLIP-ViT-B/16"  # CLIP ViT backbone, e.g. CLIP-ViT-B/16.
_C.resolution = None  # Input resolution. Filled from CLIP preprocess when None.
_C.mean = None  # Normalization mean. Filled from CLIP preprocess when None.
_C.std = None  # Normalization std. Filled from CLIP preprocess when None.

_C.seed = 42  # Use manual seed.
_C.deterministic = True  # Output reproducible results.
_C.gpu = 0  # GPU id.
_C.num_workers = 10  # Number of processes for data loading.
_C.prec_test = "fp16"  # Model precision during test. "fp16" / "fp32". Training uses AMP.

_C.num_epochs = 15
_C.batch_size = 64
_C.lr = 0.01  # AdamW lr for A, B and D.
_C.weight_decay = 5e-4
_C.grad_clip = 1.0  # Gradient clipping max norm. None = disabled.
_C.wd_lora = 0.01  # Weight decay for A, B.
_C.wd_diag = 0.0   # Weight decay for D.
_C.classifier_lr = 1e-4  # lr for the classifier.
_C.wd_cls = 0.01  # Weight decay for the classifier.

_C.group_train_tail_threshold = 20  # Classes with fewer training samples than this are "tail".

_C.mda_func = "convex"  # Minimalist data augmentation schedule: "min" / "convex" / "linear" / "concave" / "max".
_C.expand = 24  # Test-time ensembling: resize to resolution + expand, then five-crop.

_C.classifier = "CosineClassifier"
_C.classifier_scale = 25  # Logit scale for classifier.

_C.v = CN()  # Vision encoder tuner.
_C.v.hald_lora_layers = None  # None (all layers) / int (last k) / expression.
_C.v.lora_dim = None  # Rank r. Automatically set when None.
_C.v.lora_alpha = 1.0  # scale = alpha / r.
_C.v.hald_lora_targets = ["q", "v"]  # Injection targets: q/k/v/o/mlp_in/mlp_out.
_C.v.hald_lora_init = "svd"          # "svd" / "random".
_C.v.hald_lora_svd_scale = 0.0       # D = S_r * scale in "svd" init.
_C.v.hald_lora_dropout_rank  = 0.2   # Dropout on rank bottleneck z = (x @ A) * D.
_C.v.hald_lora_dropout_inout = 0.2   # Row-wise dropout on A (in_dim) and B (out_dim).

_C.test_only = False  # Load model and test.
_C.model_dir = None  # Directory to load the model checkpoint from.
_C.output_dir = None  # Directory to save the output files (like log.txt and model weights).
_C.print_freq = 10  # How often (batches) to print training information.
