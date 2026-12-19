# CFTR-Net
This repository contains the official implementation of CFTR-Net, a CycleGAN-based framework for translating visible (RGB) imagery into thermal infrared (IR) imagery for wildfire monitoring. 
## Method overview

CFTR-Net extends CycleGAN with two key components:

- **CFTR module (cross-scale thermal refinement)**: the multi-scale ResNet
  generator (`--netG multiscale_resnet_9blocks`). The encoder extracts features
  at three resolutions (full, 1/2, 1/4). The coarsest feature map is processed
  by nine residual blocks; the decoder progressively upsamples and fuses the
  encoder features with four residual blocks at each finer scale.
- **MPSD (multi-scale PatchGAN discriminator)** (`--netD multiscale`):
  three independent five-layer PatchGAN discriminators operate on the input
  downsampled to three resolutions.

In addition to the adversarial, cycle-consistency and identity losses, a
VGG-based perceptual loss (LPIPS) is applied to the cycle-reconstructed images
(`--lambda_perc`, default 0.05; set to 0 to disable).

## Installation

```bash
conda env create -f environment.yml
conda activate cftr-net
```

The environment targets PyTorch 1.12.1 with CUDA 11.3. Newer PyTorch versions
also work. The LPIPS perceptual loss downloads pretrained VGG weights
automatically on first use (an internet connection is required once).

## Dataset preparation

Organize the dataset in the unaligned two-domain layout:

```
datasets/fire/
├── trainA/    # visible (RGB) training images
├── trainB/    # infrared training images
├── testA/     # visible test images
└── testB/     # infrared test images
```

By default, domain A is visible and domain B is infrared (`--direction AtoB`).

## Training

The following command reproduces the full CFTR-Net configuration:

```bash
python train.py --dataroot ./datasets/fire \
    --name fire_cftr_net \
    --model cycle_gan \
    --netG multiscale_resnet_9blocks \
    --netD multiscale \
    --norm instance \
    --batch_size 4 \
    --lr 0.0002 \
    --n_epochs 100 --n_epochs_decay 100 \
    --lambda_A 10 --lambda_B 10 \
    --lambda_identity 0.5 \
    --lambda_perc 0.05 \
    --load_size 286 --crop_size 256 \
    --preprocess resize_and_crop
```

Checkpoints and training logs are saved to `./checkpoints/fire_cftr_net/`.



## Testing

```bash
python test.py --dataroot ./datasets/fire \
    --name fire_cftr_net \
    --model cycle_gan \
    --netG multiscale_resnet_9blocks \
    --netD multiscale \
    --phase test --epoch latest --num_test 64
```

Translated images are saved to `./results/fire_cftr_net/test_latest/images/`.

## Evaluation

Compute PSNR, SSIM and FID between the generated (`fake_B`) and reference
(`real_B`) infrared images:

```bash
python evaluate.py --results_dir ./results/fire_cftr_net/test_latest/images \
    --output metrics.txt
```

Add `--grayscale` to evaluate on single-channel (grayscale) infrared images.

## Ablation settings

- **Baseline CycleGAN**: `--netG resnet_9blocks --netD basic --lambda_perc 0`
- **Without perceptual loss**: `--lambda_perc 0`
- **Single-scale discriminator**: `--netD basic`

## Code structure

```
├── train.py                  # training script
├── test.py                   # inference script
├── evaluate.py               # PSNR / SSIM / FID evaluation
├── environment.yml           # conda environment
├── data/                     # dataset loaders
├── models/
│   ├── cycle_gan_model.py    # CycleGAN model with perceptual loss
│   ├── multiscale_networks.py# multi-scale generator and discriminator
│   ├── networks.py           # standard network building blocks
│   └── ...
├── options/                  # command-line options
└── util/                     # visualization and helper utilities
```
