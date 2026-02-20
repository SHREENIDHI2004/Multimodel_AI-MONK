import argparse
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


def load_model(model_path, num_classes, device):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def preprocess(img_path):
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(img_path).convert('RGB')
    return tf(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='model.pth')
    parser.add_argument('--image')
    parser.add_argument('--attrs', nargs='+', default=['Attr1','Attr2','Attr3','Attr4'])
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(args.attrs)
    model = load_model(args.model, num_classes, device)

    x = preprocess(args.image).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).cpu()

    print('Detection results (threshold={}):'.format(args.threshold))
    for i, name in enumerate(args.attrs):
        p = probs[i].item()
        status = '[x]' if p >= args.threshold else '[ ]'
        print(f"  {status} {name}: {p:.4f}")

    present = [name for i, name in enumerate(args.attrs) if probs[i].item() >= args.threshold]
    print('\nAttributes present:', present)


if __name__ == '__main__':
    main()
