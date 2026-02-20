import os
import argparse
from torch.utils.data import DataLoader, Subset
import torch
import torch.nn as nn
from torchvision import models, transforms
from dataset import MultiLabelDataset
from utils import save_model, plot_loss, save_checkpoint
from metrics import f1_per_class
import numpy as np


def make_sampler_weights(dataset):
    pos = dataset.pos_counts.float()
    valid = dataset.valid_counts.float()
    freq = pos / (valid + 1e-8)
    class_weight = 1.0 / (freq + 1e-6)

    sample_weights = []
    for lab in dataset.labels:
        lab = lab.float()
        w = (lab * class_weight).sum().item()
        if w == 0:
            w = class_weight.mean().item()
        sample_weights.append(w)
    return torch.tensor(sample_weights, dtype=torch.double)

from tqdm import tqdm

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = MultiLabelDataset(args.labels, args.images_dir, transform=transform)
    num_samples = len(dataset)
    if num_samples == 0:
        print("Error: No valid samples found in dataset. Check your images folder and labels file.")
        return

    indices = list(range(num_samples))
    np.random.shuffle(indices)
    split = int(np.floor(args.val_split * num_samples))
    train_idx, val_idx = indices[split:], indices[:split]

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)

    sampler = None
    if args.use_sampler:
        weights = make_sampler_weights(dataset)
        weights = weights[train_idx]
        sampler = torch.utils.data.sampler.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None), num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    num_classes = dataset.num_classes

    print(f"Loading pretrained ResNet50 for {num_classes} classes...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    model = model.to(device)

    pos_count = dataset.pos_counts.float()
    neg_count = dataset.valid_counts.float() - pos_count
    pos_weight = torch.ones(num_classes)
    for i in range(num_classes):
        if pos_count[i] > 0:
            pos_weight[i] = neg_count[i] / (pos_count[i])
    pos_weight = pos_weight.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    scaler = torch.cuda.amp.GradScaler() if args.use_amp and torch.cuda.is_available() else None

    best_val = None
    global_iter = 0
    train_losses = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, targets, mask in pbar:
            imgs = imgs.to(device)
            targets = targets.to(device).float()
            mask = mask.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                logits = model(imgs)
                loss_raw = criterion(logits, targets)
                loss_raw = loss_raw * mask
                loss = loss_raw.sum() / (mask.sum() + 1e-8)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_losses.append(loss.item())
            global_iter += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        scheduler.step()

        # validation
        model.eval()
        val_losses = []
        all_logits = []
        all_targets = []
        all_masks = []
        with torch.no_grad():
            for imgs, targets, mask in val_loader:
                imgs = imgs.to(device)
                targets = targets.to(device).float()
                mask = mask.to(device)
                logits = model(imgs)
                loss_raw = criterion(logits, targets) * mask
                loss = loss_raw.sum() / (mask.sum() + 1e-8)
                val_losses.append(loss.item())

                all_logits.append(logits.cpu())
                all_targets.append(targets.cpu())
                all_masks.append(mask.cpu())

        avg_val_loss = float(np.mean(val_losses)) if len(val_losses) > 0 else 0.0
        logits_cat = torch.cat(all_logits, dim=0) if len(all_logits) > 0 else torch.empty(0)
        targets_cat = torch.cat(all_targets, dim=0) if len(all_targets) > 0 else torch.empty(0)
        masks_cat = torch.cat(all_masks, dim=0) if len(all_masks) > 0 else torch.empty(0)
        per_class_f1, macro_f1 = f1_per_class(logits_cat, targets_cat, masks_cat, threshold=args.threshold) if logits_cat.numel() > 0 else ([0.0]*num_classes, 0.0)

        print(f"Epoch {epoch}: val_loss={avg_val_loss:.4f} macro_f1={macro_f1:.4f}")

        is_best = (best_val is None) or (macro_f1 > best_val)
        if is_best:
            best_val = macro_f1
            save_checkpoint({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'macro_f1': macro_f1}, is_best, checkpoint_path=args.checkpoint_path, best_path=args.output_model)

    save_model(model, args.output_model)
    plot_loss(train_losses, args.plot_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', default='images', help='images folder')
    parser.add_argument('--labels', default='labels.txt', help='labels file')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--output_model', default='model.pth')
    parser.add_argument('--plot_path', default='training_loss.png')
    parser.add_argument('--print_every', type=int, default=50)
    parser.add_argument('--val_split', type=float, default=0.2)
    parser.add_argument('--use_sampler', action='store_true')
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--checkpoint_path', default='checkpoint.pth')
    parser.add_argument('--step_size', type=int, default=5)
    parser.add_argument('--gamma', type=float, default=0.1)
    args = parser.parse_args()
    train(args)
