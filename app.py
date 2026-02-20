import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# --- Page Config ---
st.set_page_config(
    page_title="Monk AI - Attribute Classifier",
    page_icon="🔮",
    layout="centered"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161b22 100%);
        color: #e6edf3;
    }
    h1 {
        color: #58a6ff;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stMetric {
        background-color: #21262d;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 10px;
    }
    .attr-box {
        padding: 10px 20px;
        border-radius: 20px;
        margin: 5px;
        display: inline-block;
        font-weight: bold;
    }
    .present {
        background-color: #238636;
        color: white;
    }
    .absent {
        background-color: #da3633;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# --- Model Loading Helpers ---
@st.cache_resource
def load_trained_model(model_path, num_classes):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet50(weights=None) # Weights will be loaded from file
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        return model, device
    return None, device

def preprocess_image(image):
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return tf(image).unsqueeze(0)

# --- Main App ---
def main():
    st.title("🔮 Monk AI Attribute Classifier")
    st.markdown("### Upload an image to analyze its attributes")

    # Sidebar settings
    st.sidebar.header("Settings")
    threshold = st.sidebar.slider("Detection Threshold", 0.0, 1.0, 0.5, 0.05)
    
    attr_names = ['Attr1', 'Attr2', 'Attr3', 'Attr4'] # Matches labels.txt
    
    # Check if model exists
    MODEL_PATH = 'model.pth'
    model, device = load_trained_model(MODEL_PATH, len(attr_names))

    if model is None:
        st.error(f"Model file `{MODEL_PATH}` not found. Please run training first!")
        return

    # File Uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display Image
        image = Image.open(uploaded_file).convert('RGB')
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption='Uploaded Image', use_container_width=True)

        with col2:
            st.markdown("### Analysis Results")
            
            # Preprocess and Predict
            with st.spinner('Analyzing...'):
                input_tensor = preprocess_image(image).to(device)
                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = torch.sigmoid(logits).squeeze(0).cpu()

            # Display Results
            for i, name in enumerate(attr_names):
                prob = probs[i].item()
                is_present = prob >= threshold
                
                # Progress bar for probability
                st.write(f"**{name}**")
                color = "green" if is_present else "red"
                st.progress(prob)
                status = "✅ Present" if is_present else "❌ Absent"
                st.markdown(f"Confidence: `{prob:.4f}` | Status: **{status}**")
            
            st.divider()
            present_list = [name for i, name in enumerate(attr_names) if probs[i].item() >= threshold]
            if present_list:
                st.success(f"Final Prediction: {', '.join(present_list)}")
            else:
                st.info("No attributes detected above threshold.")

if __name__ == "__main__":
    main()
