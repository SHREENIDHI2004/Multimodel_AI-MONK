import os
import torch
import torch.nn as nn
import pandas as pd
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# Settings
MODEL_PATH = 'model.pth'
ATTR_NAMES = ['Attr1', 'Attr2', 'Attr3', 'Attr4']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_classifier(num_classes):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def get_prediction(model, image_path, transform):
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return probs

def main(input_path, output_csv='results.csv'):
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found. Please train the model first.")
        return

    model = load_classifier(len(ATTR_NAMES))
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    results = []
    
    # Check if input path exists
    if not os.path.exists(input_path):
        print(f"Error: Input path '{input_path}' not found.")
        return

    # Check if single file or folder
    if os.path.isfile(input_path):
        image_files = [input_path]
    else:
        # Sort files to maintain order
        image_files = [os.path.join(input_path, f) for f in os.listdir(input_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        image_files.sort()

    if not image_files:
        print(f"No valid images found in {input_path}")
        return

    print(f"Processing {len(image_files)} images on {DEVICE}...")
    
    for img_path in tqdm(image_files):
        try:
            probs = get_prediction(model, img_path, transform)
            res = {'image': os.path.basename(img_path)}
            for i, name in enumerate(ATTR_NAMES):
                res[name] = round(float(probs[i]), 4)
            results.append(res)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"Success! Results saved to {output_csv}")

if __name__ == "__main__":
    # You can change the input directory or single image path here
    # By default it checks the 'images' folder and outputs 'predictions.csv'
    main('images', 'predictions.csv')
