# NuCASE

**NuCASE: Exploring Nuisance Priors for Training-Free Attribute Subspace Extension in Few-Shot Class-Incremental Learning**

Accepted at **AAAI 2027**.

[**Supplementary Material (PDF)**](https://github.com/junyvlin/NuCASE/releases/download/aaai2027-supplementary/NuCASE_AAAI2027_supplementary.pdf)

Junyu Lin<sup>1,2</sup>, Kunlei Jing<sup>1,3,4,*</sup>, Hongjie Zhou<sup>1,2</sup>, Xuetao Zhang<sup>1,2</sup>, and Fei Wang<sup>1,2</sup>

<sup>1</sup> State Key Laboratory of Human-Machine Hybrid Augmented Intelligence, Xi’an Jiaotong University, Xi'an 710049, China   
<sup>2</sup> Institute of Artificial Intelligence and Robotics, Xi’an Jiaotong University, Xi'an 710049, China  
<sup>3</sup> School of Software Engineering, Xi’an Jiaotong University, Xi'an 710049, China  
<sup>4</sup> Xi'an Jiaotong University Suzhou Academy, Suzhou 215123, China   
<sup>*</sup> Corresponding author

<img src="assets/nucase-pipeline-aaai2027.webp" width="960" alt="NuCASE pipeline showing structured base attribute subspace learning and nuisance-constrained subspace extension">

## Abstract

Few-shot class-incremental learning (FSCIL) aims to incrementally acquire novel classes from only a few available samples, making models prone to novel-class *overfitting* and old-class *forgetting*. Recent methods mitigate this dilemma by avoiding incremental model updates, yet the fixed base space can hardly capture novel discriminative cues and thus degrades novel-class recognition. Accordingly, this paper argues for incrementally extending the representation space with novel subspaces in a training-free manner. However, we find that there exist class-irrelevant nuisance cues which can be absorbed into novel subspaces, causing *novel-subspace ambiguity* by obscuring novel discriminative evidence and *old-novel confusion* by spuriously activating novel subspaces for old-class samples. Inspired by this, we propose to explore a nuisance-prior subspace from abundant base features to constrain training-free subspace extension and devise **NuCASE**, a **Nu**isance-**C**onstrained **A**ttribute **S**ubspace **E**xtension framework. It leverages visually grounded attribute relations to identify fine-grained cues to learn a discriminative base attribute subspace, whose residuals expose nuisance cues as a prior to construct a nuisance-prior subspace. During incremental sessions, NuCASE extends the current representation space by isolating a novel-specific attribute subspace under the constraint of the nuisance prior, without requiring any model updates. Extensive experiments on CUB200, CIFAR100, and *mini*-ImageNet demonstrate its state-of-the-art performance.

## Setup

Install CUDA-enabled PyTorch and matching torchvision, then install the remaining dependencies.

```bash
pip install transformers peft scikit-learn tqdm numpy pandas timm
```

### Datasets

Use the three FSCIL benchmarks described in the [PriViLege paper (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Park_Pre-trained_Vision_and_Language_Transformers_Are_Few-Shot_Incremental_Learners_CVPR_2024_paper.pdf). See the [PriViLege repository](https://github.com/KU-VGI/PriViLege) for its session splits. NuCASE includes the 5-shot session lists in `data/index_list_5shot/`.

- **[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html):** The loader downloads the dataset on the first run.
- **[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/):** Extract the dataset under `data/CUB_200_2011/`.
- **[mini-ImageNet](https://github.com/yaoyao-liu/mini-imagenet-tools):** Place the images in `data/miniimagenet/images/` and copy `train.csv` and `test.csv` from `data/index_list_5shot/mini_imagenet/` to `data/miniimagenet/split/`. Keep the image filenames specified in the split CSVs.

To use another location for the datasets, change `data_dir` in `run_script/run_train.py` or pass `-dataroot <path>` to `train.py`.

### Model weights

- **ViT-B/16:** The model loads `google/vit-base-patch16-224` from Hugging Face by default. For offline use, place the model files in `local_models/vit_localpath_in1k/`.
- **DINOv2 ViT-S/14:** The default configuration in `run_script/run_train.py` reuses the 384-attribute vocabulary and class-attribute arrays in `checkpoint/Vocabulary_Info/`, so **you do not need to download DINOv2 weights**. To rebuild the cache, clone the [DINOv2 repository](https://github.com/facebookresearch/dinov2) to `local_models/dino/dinov2_repo/` and place the [pretrained weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) at `local_models/dino/dinov2_vits14_pretrain.pth`.

## Run

From the repository root, run the default 5-shot CIFAR-100 configuration.

```bash
python run_script/run_train.py
```

Select `cub200` or `mini_imagenet` in `run_script/run_train.py` to run another benchmark. The script trains the base session and then runs the training-free incremental sessions. Checkpoints and logs are saved under `checkpoint/NuCASE/`.
