import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm

# 1. Dataset Class Definition
class ExpressionDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 1. CSV에서 경로가 포함된 이름을 가져옴
        raw_img_path = self.data_frame.iloc[idx, 0]
        
        # 2. os.path.basename을 사용하여 파일명만 추출
        img_name = os.path.basename(raw_img_path)
        
        # 3. 실제 이미지가 들어있는 'data/dataset'과 파일명을 결합
        img_path = os.path.join(self.img_dir, img_name)
        
        # 4. 이미지 열기
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"❌ 파일을 찾을 수 없습니다: {img_path}")
            raise
            
        label = int(self.data_frame.iloc[idx, 1])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def train_model():
    # --- Configurations ---
    img_base_path = 'data/dataset'
    train_csv = 'data/train.csv'
    val_csv = 'data/val.csv'
    
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # --- Data Preparation ---
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = ExpressionDataset(csv_file=train_csv, img_dir=img_base_path, transform=transform)
    val_dataset = ExpressionDataset(csv_file=val_csv, img_dir=img_base_path, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 클래스 개수 확인
    num_classes = len(pd.read_csv(train_csv).iloc[:, 1].unique())
    print(f"✅ Number of classes: {num_classes}")

    # --- Model Setup ---
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    # --- Loss and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- Training Loop ---
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 10)

        # Training Phase
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in tqdm(train_loader, desc="Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)

        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_corrects = 0

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)

        val_loss = val_loss / len(val_dataset)
        val_acc = val_corrects.double() / len(val_dataset)

        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # --- Save Best Model ---
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"⭐ Best model saved with accuracy: {best_acc:.4f}")

    print(f"\nTraining complete. Best Val Acc: {best_acc:4f}")

if __name__ == "__main__":
    train_model()
