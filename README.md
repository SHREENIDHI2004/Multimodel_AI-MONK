# Multilabel classification (walkthrough)

This project provides code to fine-tune an ImageNet-pretrained ResNet50 for a 4-attribute multi-label problem with NA handling and class-imbalance mitigation.

Files
- `dataset.py`: dataset loader that parses `labels.txt`, treats `NA` as missing (masked) and computes class counts.
- `train.py`: training script to fine-tune ResNet50, uses masked BCEWithLogitsLoss and `pos_weight` to handle imbalance. Saves `model.pth` and produces `training_loss.png`.
- `infer.py`: inference script; loads `model.pth` and prints detected attributes for an input image.
- `utils.py`: helpers for saving model and plotting loss.
- `requirements.txt`: Python dependencies.

Quick start
1. Put images in an `images` folder and ensure `labels.txt` is in repository root. `labels.txt` rows: `image_name attr1 attr2 attr3 attr4` with values `1`, `0`, or `NA`.
2. Install deps (recommended in a venv):

```powershell
python -m pip install -r requirements.txt
```

3. Train (example):

```powershell
python train.py --images_dir images --labels labels.txt --epochs 3 --batch_size 8 --output_model model.pth --plot_path training_loss.png
```

4. Inference (example):

```powershell
python infer.py --model model.pth --image images/image_0.jpg --attrs Attr1 Attr2 Attr3 Attr4
```

Notes and choices
- NA handling: entries with `NA` are masked out of the loss (they do not contribute to gradients). This keeps images in dataset but ignores unknown labels for those classes.
- Imbalance: per-class `pos_weight` is computed from label counts (neg/pos). This helps BCE to weight positives more when rare.
- Augmentations: training uses `RandomResizedCrop` and `RandomHorizontalFlip`. You can add color jitter, random rotation, or stronger augmentation (AutoAugment, MixUp) for more robustness.
- Further improvements: use a `WeightedRandomSampler` to oversample rare classes, use focal loss for hard examples, run longer training with learning rate scheduler, or try different backbones (EfficientNet).

Plots
- The training loss plot is saved with X-axis `iteration_number`, Y-axis `training_loss` and title `Aimonk_multilabel_problem` as requested.
