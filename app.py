import torch
import timm
import torchvision.transforms as transforms
from PIL import Image

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Model
model = timm.create_model(
    'vit_base_patch16_224',
    pretrained=False,
    num_classes=4
)
import os
import urllib.request

MODEL_URL = "https://huggingface.co/AnantVaibhav01/vit-brain-tumor-model/resolve/main/best_vit_brain_mri.pth"
MODEL_PATH = "best_vit_brain_mri.pth"

if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded")


model.load_state_dict(
    torch.load("best_vit_brain_mri.pth", map_location=device)
)

model = model.to(device)
model.eval()

# Image Transform (MATCH NOTEBOOK)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Class Names (VERY IMPORTANT)
classes = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

# Prediction Function
def predict(image: Image.Image):
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        pred = torch.argmax(outputs, dim=1).item()

    return classes[pred]


import gradio as gr

def gradio_predict(image):
    return predict(image)

interface = gr.Interface(
    fn=gradio_predict,
    inputs=gr.Image(type="pil", label="Upload Brain MRI"),
    outputs=gr.Label(label="Predicted Tumor Type"),
    title="Brain Tumor Detection using Vision Transformer",
    description="Upload a brain MRI scan to classify tumor type using a Vision Transformer (ViT) model."
)

if __name__ == "__main__":
    interface.launch()
