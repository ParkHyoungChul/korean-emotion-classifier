import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cvlib as cv
import cv2
import numpy as np
import argparse

def detect_and_crop_face(image_path):
    """
    Detects the first face in the image and crops it.
    Matches the logic in image_prepro.ipynb
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    faces, _ = cv.detect_face(img, enable_gpu=False)
    if not faces:
        return None
    
    x1, y1, x2, y2 = faces[0]
    # Ensure coordinates are within bounds
    x1, y1 = max(0, x1), max(0, y1)
    y2, x2 = min(img.shape[0], y2), min(img.shape[1], x2)
    
    roi = img[y1:y2, x1:x2]
    # Convert BGR to RGB for PIL
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return Image.fromarray(roi_rgb)

def load_model(model_path, num_classes, device):
    """
    Loads the EfficientNet-B0 model architecture and weights.
    Matches the architecture in train.py
    """
    model = models.efficientnet_b0(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def predict(image_path, model_path):
    # Mapping from index to emotion (based on actual training data)
    # The model was trained with 4 classes: angry(0), happy(2), neutral(3), sad(4)
    # But the embarrassed(1) class seems to be missing or merged
    emotion_map = {
        0: 'Angry',
        1: 'Happy',
        2: 'Neutral',
        3: 'Sad'
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Detect and crop face
    face_img = detect_and_crop_face(image_path)
    if face_img is None:
        print("❌ No face detected. Using the full image instead.")
        face_img = Image.open(image_path).convert('RGB')
    
    # 2. Preprocessing (matching train.py)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(face_img).unsqueeze(0).to(device)
    
    # 3. Load model
    # Note: num_classes is 4 based on the actual training data
    model = load_model(model_path, num_classes=4, device=device)
    
    # 4. Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
    
    emotion = emotion_map[predicted_idx.item()]
    print(f"✅ Prediction: {emotion} ({confidence.item()*100:.2f}%)")
    return emotion, confidence.item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emotion Classification Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--model", type=str, default="best_model.pth", help="Path to the model file")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"❌ Error: Image file {args.image} not found.")
    elif not os.path.exists(args.model):
        print(f"❌ Error: Model file {args.model} not found.")
    else:
        predict(args.image, args.model)
