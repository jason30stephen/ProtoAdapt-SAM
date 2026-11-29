# ProtoAdapt-SAM

PyTorch implementation of **ProtoAdapt-SAM** for few-shot remote sensing segmentation. ProtoAdapt-SAM uses a ResNet-50 matching backbone to guide SAM ViT-H with support prototypes and a region prior.

Train and evaluate ProtoAdapt-SAM on **iSAID-5i** using the instructions below.

## Requirements

- Python 3.10
- PyTorch 2.0.1
- torchvision 0.15.2
- CUDA 11.8

Install PyTorch and the remaining dependencies:

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Run the following commands from the repository root.

## Dataset Preparation

Download [iSAID.tar.gz](https://pan.baidu.com/s/1CTJfSfjVPx2XhaGiKhZQKA?pwd=did7)
(extraction code: `did7`) and extract the 256 × 256 patches into this layout:

```text
data/iSAID/
├── train/
│   ├── images/
│   └── semantic_png/
└── val/
    ├── images/
    └── semantic_png/
```

The fold lists are in `datasets/iSAID/fss_list/`. Set `data_root` in
`config.py` if your images and masks are stored elsewhere.

## Pretrained Models

Download the **SAM ViT-H** checkpoint from
[Segment Anything](https://github.com/facebookresearch/segment-anything#model-checkpoints)
and save it as `sam_vit_h.pth` in the repository root. The modified
`segment_anything` package is included in this repository.

ResNet-50 ImageNet weights are downloaded automatically by torchvision on first
use. An alternative SAM checkpoint path can be set in `config.py`.

## Trained Model Weights

The trained **ResNet-50** models for **iSAID-5i** are available on Baidu Netdisk.

| Setting | Download Link | Extraction Code |
| --- | --- | --- |
| 1-shot | [Download](https://pan.baidu.com/s/1igi3vCKIPogKGcoDvqgJmw?pwd=sxe2) | `sxe2` |
| 5-shot | [Download](https://pan.baidu.com/s/12huAFaLXsjOLrJpCTsRkhA?pwd=csys) | `csys` |

Use the downloaded checkpoint path with `--checkpoint` when testing, and select
the corresponding `--fold` and `--k-shot` settings.

## Training

Train the 1-shot model on iSAID Fold 0:

```bash
python train.py --dataset isaid --fold 0 --k-shot 1 --exp-tag full
```

Train folds 0, 1, and 2 separately for each shot setting. For 5-shot
training, set `--k-shot 5`.

The default setting uses **one GPU, batch size 4 and 50 epochs**. Learning-rate
warmup lasts 10 epochs, and the MoE entropy regularizer is active for the first
30 epochs. Training settings can be adjusted in `config.py`.

The best checkpoint is saved to
`checkpoints/isaid/fold<fold>/shot<shot>/<exp_tag>_best.pth`.

## Testing

Evaluate the trained model on one fold:

```bash
python test.py --dataset isaid --fold 0 --k-shot 1 --checkpoint checkpoints/isaid/fold0/shot1/full_best.pth
```

Evaluate all folds after training the corresponding models:

```bash
python test.py --dataset isaid --all-folds --k-shot 1 --checkpoint-template 'checkpoints/isaid/fold{fold}/shot1/full_best.pth'
```

Evaluation uses 1,000 class-balanced iSAID test episodes per fold by default.

## Acknowledgements

This project builds on [Segment Anything](https://github.com/facebookresearch/segment-anything).
The upstream SAM code is distributed under the [Apache License 2.0](segment_anything/LICENSE).
