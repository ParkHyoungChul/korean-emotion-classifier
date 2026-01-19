import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cvlib as cv
import cv2
import numpy as np
import os

# Emotion mapping
EMOTION_MAP = {
    0: 'Angry',
    1: 'Happy',
    2: 'Neutral',
    3: 'Sad'
}

# Emoji mapping for visual appeal
EMOTION_EMOJI = {
    'Angry': '😠',
    'Happy': '😊',
    'Neutral': '😐',
    'Sad': '😢'
}

@st.cache_resource
def load_model(model_path='best_model.pth'):
    """Load the trained model (cached for performance)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = models.efficientnet_b0(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 4)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model, device

def detect_and_crop_face(image):
    """Detect and crop face from PIL Image"""
    # Convert PIL to OpenCV format
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    faces, _ = cv.detect_face(img_cv, enable_gpu=False)
    if not faces:
        return None, None
    
    x1, y1, x2, y2 = faces[0]
    x1, y1 = max(0, x1), max(0, y1)
    y2, x2 = min(img_cv.shape[0], y2), min(img_cv.shape[1], x2)
    
    roi = img_cv[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return Image.fromarray(roi_rgb), (x1, y1, x2, y2)

def predict_emotion(image, model, device):
    """Predict emotion from image"""
    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    
    return probabilities.cpu().numpy()

# Streamlit UI
st.set_page_config(
    page_title="Emotion Classification",
    page_icon="😊",
    layout="wide"
)

st.title("😊 Emotion Classification App")
st.markdown("Upload an image to detect facial emotions!")

# Sidebar
with st.sidebar:
    st.header("About")
    st.info(
        "This app uses a trained EfficientNet-B0 model to classify "
        "facial emotions into 4 categories: Angry, Happy, Neutral, and Sad."
    )
    st.markdown("### How to use:")
    st.markdown("1. Upload an image")
    st.markdown("2. Wait for face detection")
    st.markdown("3. View the prediction results")

# Main content
uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Load and display original image
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, width=300)
    
    # Detect face
    with st.spinner("Detecting face..."):
        face_img, face_coords = detect_and_crop_face(image)
    
    if face_img is None:
        st.warning("⚠️ No face detected. Using the full image for prediction.")
        face_img = image
        face_coords = None
    else:
        st.success("✅ Face detected!")
    
    with col2:
        st.subheader("Detected Face" if face_coords else "Full Image")
        st.image(face_img, width=300)
    
    # Load model and predict
    with st.spinner("Analyzing emotion..."):
        model, device = load_model()
        probabilities = predict_emotion(face_img, model, device)
    
    # Display results
    st.markdown("---")
    st.subheader("🎯 Prediction Results")
    
    # Get top prediction
    predicted_idx = np.argmax(probabilities)
    predicted_emotion = EMOTION_MAP[predicted_idx]
    confidence = probabilities[predicted_idx] * 100
    
    # Display main prediction
    st.markdown(
        f"<h2 style='text-align: center;'>"
        f"{EMOTION_EMOJI[predicted_emotion]} {predicted_emotion} "
        f"({confidence:.2f}%)"
        f"</h2>",
        unsafe_allow_html=True
    )
    
    # Display all probabilities
    st.markdown("### All Emotion Probabilities")
    
    # Create columns for each emotion
    cols = st.columns(4)
    for idx, (emotion_idx, emotion_name) in enumerate(EMOTION_MAP.items()):
        with cols[idx]:
            prob = probabilities[emotion_idx] * 100
            st.metric(
                label=f"{EMOTION_EMOJI[emotion_name]} {emotion_name}",
                value=f"{prob:.2f}%"
            )
    
    # Progress bars
    st.markdown("### Confidence Distribution")
    for emotion_idx, emotion_name in EMOTION_MAP.items():
        prob = probabilities[emotion_idx]
        st.write(f"{EMOTION_EMOJI[emotion_name]} {emotion_name}")
        st.progress(float(prob))

else:
    # Show example when no image is uploaded
    st.info("👆 Please upload an image to get started!")
    
    # Add example section
    st.markdown("### 📸 Example")
    st.markdown("Upload a portrait photo and the app will:")
    st.markdown("- Detect the face in the image")
    st.markdown("- Classify the emotion")
    st.markdown("- Show confidence scores for all emotions")
