import argparse
import importlib
from utils import *
import torch

MODEL_DIR = None
DATA_DIR = './local_datasets/'
PROJECT = 'base'


def get_command_line_parser():
    parser = argparse.ArgumentParser()

    # ---- Dataset & experiment ----
    parser.add_argument('-project', type=str, default=PROJECT)
    parser.add_argument('-dataset', type=str, default='cub200',
choices=['mini_imagenet', 'cub200', 'cifar100', 'imagenet_r'])
    parser.add_argument('-dataroot', type=str, default=DATA_DIR)
    parser.add_argument('-out', type=str, default="NuCASE")

    # ---- Training schedule ----
    parser.add_argument('-epochs_base', type=int, default=50)
    parser.add_argument('-epochs_new', type=int, default=20)
    parser.add_argument('-lr_base', type=float, default=0.1)
    parser.add_argument('-lr_new', type=float, default=2e-4)
    parser.add_argument('-schedule', type=str, default='Step',
                        choices=['Step', 'Milestone', 'Cosine'])
    parser.add_argument('-milestones', nargs='+', type=int, default=[60, 70])
    parser.add_argument('-step', type=int, default=80)
    parser.add_argument('-decay', type=float, default=0.0005)
    parser.add_argument('-momentum', type=float, default=0.9)
    parser.add_argument('-gamma', type=float, default=0.1)
    parser.add_argument('-not_data_init', action='store_true',
                        help='using average data embedding to init or not')

    # ---- Batch sizes ----
    parser.add_argument('-batch_size_base', type=int, default=128)
    parser.add_argument('-batch_size_new', type=int, default=0)
    parser.add_argument('-test_batch_size', type=int, default=128)

    # ---- Classification modes ----
    parser.add_argument('-base_mode', type=str, default='ft_cos',
                        choices=['ft_dot', 'ft_cos'])
    parser.add_argument('-new_mode', type=str, default='avg_cos',
                        choices=['ft_dot', 'ft_cos', 'avg_cos', 'ft_comb', 'ft_euc'])

    # ---- Episode learning (unused by default, kept for compat) ----
    parser.add_argument('-train_episode', type=int, default=50)
    parser.add_argument('-episode_shot', type=int, default=1)
    parser.add_argument('-episode_way', type=int, default=15)
    parser.add_argument('-episode_query', type=int, default=15)

    # ---- CEC (unused, kept for compat) ----
    parser.add_argument('-lrg', type=float, default=0.1)
    parser.add_argument('-low_shot', type=int, default=1)
    parser.add_argument('-low_way', type=int, default=15)

    # ---- Session control ----
    parser.add_argument('-start_session', type=int, default=1)
    parser.add_argument('-model_dir', type=str, default=MODEL_DIR)
    parser.add_argument('-set_no_val', action='store_true')

    # ---- Hardware ----
    parser.add_argument('-gpu', default='2, 3')
    parser.add_argument('-num_workers', type=int, default=4)
    parser.add_argument('-seed', type=int, default=-1)
    parser.add_argument('-debug', action='store_true')
    parser.add_argument('-rotation', action='store_true')
    parser.add_argument('-fraction_to_keep', type=float, default=0.1)
    parser.add_argument('-use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision (AMP) for faster training')

    # ---- Model flags ----
    parser.add_argument('-vit', action='store_true')
    parser.add_argument('-scratch', action='store_true')
    parser.add_argument('-no_ortho', action='store_true', default=False,
                        help='Disable orthogonal constraint on S (ablation)')
    parser.add_argument('-svd_expand', action='store_true', default=False,
                        help='Use pure SVD instead of MMC-LDA for S expansion (ablation)')

    # ---- Fine-tuning method ----
    parser.add_argument('-ft_method', type=str, default='lora',
                        choices=['lora', 'prompt'],
                        help='Fine-tuning method: lora (default) or prompt')
    parser.add_argument('-lora_layers', type=int, default=0,
                        help='Number of ViT layers to apply LoRA (0=all 12, 1=first layer only, 10=first 10)')
    parser.add_argument('-prompt_layers', type=int, default=8,
                        help='Number of ViT layers to insert prompts (1-indexed, default 8)')
    parser.add_argument('-prompt_length', type=int, default=5,
                        help='Number of prompt tokens per layer (default 5)')

    # ---- LoRA config ----
    parser.add_argument('-r', type=int, default=8,
                        help='LoRA rank')

    # ---- Cross-attention config ----
    parser.add_argument('-attn_heads', type=int, default=4,
                        help='Number of heads in attribute cross-attention (must divide attr_num)')
    parser.add_argument('-alpha', default=1, type=int,
                        help='LoRA scaling factor')

    # ---- Backbone architecture ----
    parser.add_argument('-backbone', default='vit', type=str,
                        choices=['vit', 'resnet'],
                        help='Backbone: vit (ViT-B/16) or resnet (ResNet-18)')

    # ---- ViT pretrained weights ----
    parser.add_argument('-vit_weights', default='in1k', type=str,
                        choices=['in1k', 'in21k'],
                        help='ViT pretrained weights: in1k (ImageNet-1K) or in21k (ImageNet-21K)')

    # ---- Image encoder (for ViT backbone) ----
    parser.add_argument('-image_encoder', default='vit', type=str,
                        choices=['clip', 'vit', 'resnet'])

    # ---- DINO teacher ----
    parser.add_argument('-attr_encoder', default='dino_v2_s', type=str,
                        choices=['dino_v2_s', 'dino_v3_s'])
    parser.add_argument('-attr_num', default=512, type=int,
                        help='Number of attribute clusters k')

    # ---- Temperature parameters ----
    parser.add_argument('-temperature', default=0.07, type=float,
                        help='Temperature for test-phase cosine logits')
    parser.add_argument('-tau_dino', default=0.07, type=float,
                        help='Temperature for DINO pseudo-label softmax')
    parser.add_argument('-tau_main', default=0.07, type=float,
                        help='Temperature for spatial softmax and covariance')
    parser.add_argument('-tau_spatial', default=0.07, type=float,
                        help='Temperature for spatial softmax in DINO anchor dictionary')
    parser.add_argument('-tau_attr', default=0.1, type=float,
                        help='Temperature for pre-computed DINO attribute softmax dictionary')
    # ---- Loss weights ----
    parser.add_argument('-lambda_align', default=1.0, type=float,
                        help='Alignment loss weight λ_1 (legacy, kept for compat)')
    parser.add_argument('-lambda_attr', default=1.0, type=float,
                        help='Attribute alignment loss weight (per-sample v_attr → DINO anchor)')
    parser.add_argument('-lambda_recon', default=1.0, type=float,
                        help='Reconstruction loss weight λ_2')
    parser.add_argument('-scale_value', default=30.0, type=float,
                        help='Cosine classifier temperature scale')
    parser.add_argument('-margin', default=0.4, type=float,
                        help='Margin m₁ for CosFace: subtract from correct class (default: 0.4)')
    parser.add_argument('-margin2', default=0.0, type=float,
                        help='Margin m₂ for CosFace: add to wrong classes (default: 0.0)')

    # ---- Learning rates ----
    parser.add_argument('-lr_lora', default=0.07, type=float,
                        help='Learning rate for LoRA parameters (ViT only)')
    parser.add_argument('-lr_res', default=1e-3, type=float,
                        help='Learning rate for ResNet backbone (ResNet only, full fine-tuning)')

    # ---- Testing frequency ----
    parser.add_argument('-test_fq', default=3, type=int,
                        help='Test frequency before test_start_epoch')
    parser.add_argument('-test_start_epoch', default=50, type=int,
                        help='Epoch after which testing happens every epoch')

    # ---- Classification strategy ----
    parser.add_argument('-cls_strategy', default='cosine', type=str,
                        choices=['euclidean', 'cosine'])

    # ---- Few-shot setting ----
    parser.add_argument('-shot', type=int, default=5, choices=[1, 3, 5, 10],
                        help='Number of shots per class in incremental sessions '
                             '(controls which index_list_{shot}shot folder to load from)')

    # ---- Incremental S expansion (adaptive threshold-based) ----
    parser.add_argument('-no_expand', action='store_true', default=False,
                        help='Disable incremental S expansion entirely')
    parser.add_argument('-no_expand_nuis', action='store_true', default=False,
                        help='Keep S_nuis fixed after base session (no per-session nuis accumulation)')
    parser.add_argument('-tau_nuis', default=0.10, type=float,
                        help='Relative MSE threshold for adaptive k_nuis')
    parser.add_argument('-mmc_gamma', default=1.0, type=float,
                        help='MMC class compactness weight γ (default 1.0)')
    parser.add_argument('-tau_new', default=0.5, type=float,
                        help='Fraction of positive eigenvalue energy to retain for k₂ (default 0.5)')
    parser.add_argument('-update_proto', action='store_true', default=False,
                        help='Enable prototype update via S_new residuals after expansion')

    # ---- Incremental loading ----
    parser.add_argument('-model_load_path', type=str,
                        default="")
    parser.add_argument('-inc_load_model', action='store_true',
                        help='Load base checkpoint when starting from incremental session')

    return parser


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    devices = [d for d in range(torch.cuda.device_count())]
    device_names = [torch.cuda.get_device_name(d) for d in devices]
    print('GPU COUNT', torch.cuda.device_count())
    print("Devices:", devices)
    print("Device Name:", device_names)

    parser = get_command_line_parser()
    args = parser.parse_args()

    set_seed(args.seed)
    pprint(vars(args))
    args.num_gpu = set_gpu(args)
    trainer = importlib.import_module('models.%s.Fscil_trainer' % (args.project)).FSCILTrainer(args)
    trainer.train()
