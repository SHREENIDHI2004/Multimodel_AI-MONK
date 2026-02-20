import torch
import numpy as np


def sigmoid(x):
    return 1 / (1 + torch.exp(-x))


def f1_per_class(logits, targets, mask, threshold=0.5):
    probs = sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = targets.float()
    mask = mask.float()

    # only consider valid entries
    preds = preds * mask
    targets = targets * mask

    eps = 1e-8
    tp = (preds * targets).sum(dim=0)
    fp = (preds * (1 - targets)).sum(dim=0)
    fn = ((1 - preds) * targets).sum(dim=0)

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    # return per-class f1 and macro f1
    macro = f1.mean().item()
    return f1.tolist(), macro
