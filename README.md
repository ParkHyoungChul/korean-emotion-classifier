# Korean Emotion Classifier

A deep learning-based facial emotion classification system using EfficientNet-B0, trained on Korean facial expression data.

## 🎯 Features

- **4 Emotion Classes**: Angry, Happy, Neutral, Sad
- **Face Detection**: Automatic face detection and cropping using cvlib
- **Deep Learning Model**: EfficientNet-B0 architecture
- **Interactive Web App**: Streamlit-based user interface
- **Real-time Inference**: Fast emotion prediction with confidence scores

## 📊 Model Architecture

- **Base Model**: EfficientNet-B0 (pretrained on ImageNet)
- **Input Size**: 224x224 RGB images
- **Output**: 4-class emotion classification
- **Training**: Custom dataset with data augmentation

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/korean-emotion-classifier.git
cd korean-emotion-classifier
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch torchvision streamlit opencv-python cvlib pillow numpy
```

4. Download the trained model:
   - Contact the repository owner for `best_model.pth`
   - Place it in the project root directory

### Running the App

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## 📁 Project Structure

```
.
├── app.py                          # Streamlit web application
├── inference.py                    # Standalone inference script
├── train.py                        # Model training script
├── colab_train.ipynb              # Google Colab training notebook
├── image_prepro.ipynb             # Image preprocessing notebook
├── model_evaluation.ipynb         # Model evaluation and metrics
├── data_split_and_verify.ipynb    # Dataset splitting utilities
└── README.md                       # This file
```

## 🔧 Usage

### Web Application

Upload an image through the Streamlit interface to get emotion predictions with confidence scores.

### Command Line Inference

```python
from inference import predict_emotion_from_path

result = predict_emotion_from_path('path/to/image.jpg')
print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2f}%")
```

## 📈 Training

To train the model on your own dataset:

1. Prepare your dataset in the required format
2. Run the training script:
```bash
python train.py
```

Or use the Google Colab notebook for GPU acceleration.

## 🎨 Dataset

The model was trained on a Korean facial expression dataset with the following distribution:
- Angry
- Happy
- Neutral
- Sad

**Note**: The dataset is not included in this repository due to size constraints. Contact the repository owner for access.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- cvlib for face detection
- Streamlit for the web interface

## 📧 Contact

For questions or collaboration, please open an issue on GitHub.
