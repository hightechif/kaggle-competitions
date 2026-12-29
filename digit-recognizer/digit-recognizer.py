# %% [code] {"execution":{"iopub.status.busy":"2025-12-10T07:05:10.631249Z","iopub.execute_input":"2025-12-10T07:05:10.631803Z","iopub.status.idle":"2025-12-10T07:05:10.652576Z","shell.execute_reply.started":"2025-12-10T07:05:10.631775Z","shell.execute_reply":"2025-12-10T07:05:10.651231Z"}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% [code] {"execution":{"iopub.status.busy":"2025-12-10T07:31:29.135088Z","iopub.execute_input":"2025-12-10T07:31:29.135498Z","iopub.status.idle":"2025-12-10T07:36:35.994264Z","shell.execute_reply.started":"2025-12-10T07:31:29.135471Z","shell.execute_reply":"2025-12-10T07:36:35.992491Z"}}


# --- CONFIGURATION ---
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# --- 1. DATA PREPARATION ---

class MNISTDataset(Dataset):
    """Custom Dataset for loading Kaggle's CSV format MNIST data"""
    def __init__(self, data, labels=None, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Reshape flat 784 pixel array into (1, 28, 28) image
        # PyTorch expects (Channels, Height, Width)
        image = self.data[idx].reshape(1, 28, 28).astype(np.float32)
        
        # Normalize pixel values to 0-1 range
        image = image / 255.0
        
        # Convert to Tensor
        image_tensor = torch.tensor(image)
        
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return image_tensor, label
        else:
            return image_tensor

# Load data from Kaggle inputs
train_df = pd.read_csv('/kaggle/input/digit-recognizer/train.csv')
test_df = pd.read_csv('/kaggle/input/digit-recognizer/test.csv')

# Split features (pixels) and labels
X = train_df.iloc[:, 1:].values # All columns except the first
y = train_df.iloc[:, 0].values  # The first column is the label

# Create Train/Validation split (80% train, 20% validation)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Datasets and DataLoaders
train_dataset = MNISTDataset(X_train, y_train)
val_dataset = MNISTDataset(X_val, y_val)
test_dataset = MNISTDataset(test_df.values) # Test data has no labels

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 2. MODEL DEFINITION (CNN) ---

class DigitModel(nn.Module):
    def __init__(self):
        super(DigitModel, self).__init__()
        
        # Feature Extractor (Convolutional Layers)
        self.features = nn.Sequential(
            # Layer 1: Conv -> ReLU -> MaxPool
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 2: Conv -> ReLU -> MaxPool
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Classifier (Fully Connected Layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), # 64 channels * 7x7 image size
            nn.ReLU(),
            nn.Dropout(0.5),            # Prevents overfitting
            nn.Linear(128, 10)          # Output: 10 digits (0-9)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = DigitModel().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 3. TRAINING LOOP ---

print("Starting Training...")
for epoch in range(EPOCHS):
    model.train() # Set model to training mode
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimization
        optimizer.zero_grad() # Clear old gradients
        loss.backward()       # Calculate new gradients
        optimizer.step()      # Update weights
        
        running_loss += loss.item()
    
    # Validation phase
    model.eval() # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad(): # No need to calculate gradients for validation
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    val_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}, Val Acc: {val_acc:.2f}%")

# --- 4. PREDICTION & SUBMISSION ---

print("Generating predictions...")
model.eval()
predictions = []

with torch.no_grad():
    for images in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        predictions.extend(predicted.cpu().numpy())

# Create submission CSV
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})

submission.to_csv('submission.csv', index=False)
print("Submission file saved as 'submission.csv'!")