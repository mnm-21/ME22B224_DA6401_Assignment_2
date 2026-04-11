# DA6401 Assignment 2

**Roll Number:** ME22B224

This repo contains my code for the Oxford-IIIT Pet dataset visual perception pipeline. It includes models for classification, localization, and segmentation.

## Submission Links

- **WandB Report:** [WandB Report Link](https://wandb.ai/mayank-chandak21-/ME22B224_DA6401_Assignment_2/reports/Assignment-2-ME22B224--VmlldzoxNjQzMjgwNw?accessToken=0acptnkfpmfyq6xp6j0dbcewjaw45dbsr38i9nnswvt0wgz48f68tyozkip84koq)
- **GitHub Repo:** [GitHub Link](https://github.com/mnm-21/ME22B224_DA6401_Assignment_2.git)

## Running the Code

### 1. Training

*(Note: You need to download the dataset yourself. Pass its path using the `--data_root` flag.)*

You can train the models using `train.py`. Use the `--task` flag to choose what to train.

**Classification:**
```bash
python train.py --task classification --data_root <path_to_dataset> --epochs 30 --batch_size 32
```

**Localization:**
```bash
python train.py --task localization --data_root <path_to_dataset> --epochs 30 --batch_size 32
```

**Segmentation:**
```bash
python train.py --task segmentation --data_root <path_to_dataset> --epochs 30 --batch_size 32
```

**Multi-Task:**
```bash
python train.py --task multitask --data_root <path_to_dataset> --epochs 30 --batch_size 32
```

*(Note: Other optional arguments include `--lr`, `--dropout_p`, and `--workers`.)*

### 2. Inference

To evaluate and run inference on a specific image, use `inference.py`.

```bash
python inference.py --image path/to/image.jpg --output inference_result.png
```
*(Default checkpoint paths are used unless specified with `--classifier_path`, `--localizer_path`, and `--unet_path`.)*
