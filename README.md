# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset

Image denoising is the process of removing unwanted noise from images while preserving important features. The objective is to build an Autoencoder model that takes noisy images as input and reconstructs clean images as output.

Dataset:
- Dataset: MNIST handwritten digits dataset.
- Training images: 60,000.
- Testing images: 10,000.
- Image size: 28 × 28 pixels.
- Image format: Grayscale.
## DESIGN STEPS
### STEP 1: 

Import the required libraries such as PyTorch, NumPy, Matplotlib and Torchvision.
### STEP 2: 

Load the MNIST dataset and convert images into tensors using appropriate transformations.

### STEP 3: 

Add random Gaussian noise to the original images and clamp pixel values between 0 and 1.

### STEP 4: 


Build a Denoising Autoencoder using convolutional layers for encoding and transposed convolutional layers for decoding.
### STEP 5: 


Train the model using Mean Squared Error (MSE) loss and the Adam optimizer to reconstruct clean images from noisy images.
### STEP 6: 


Evaluate the trained model and visualize the original, noisy and denoised images to verify the performance.


## PROGRAM

### Name: KOMALAVARSHINI.S

### Register Number: 212224230133

```
# Autoencoder for Image Denoising using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Transform: Normalize and convert to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])
# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)
# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [1,28,28] -> [32,14,14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # [32,14,14] -> [64,7,7]
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # [64,7,7] -> [32,14,14]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # [32,14,14] -> [1,28,28]
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
        # Initialize model, loss function and optimizer
model = DenoisingAutoencoder().to(device)
criterion = nn.MSELoss()               # Mean Squared Error for reconstruction
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Print model summary
print("Name: KOMALAVARSHINI.S\nReg no: 212224230133")
summary(model, input_size=(1, 28, 28))
# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)

            optimizer.zero_grad()
            outputs = model(noisy_images)
            loss = criterion(outputs, images)   # Compare denoised output vs original clean image
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name: KOMALAVARSHINI.S ")
    print("Register Number:212224230133 ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
# Run training and visualization
train(model, train_loader, criterion, optimizer, epochs=5)
visualize_denoising(model, test_loader)


```

### OUTPUT
<img width="735" height="396" alt="image" src="https://github.com/user-attachments/assets/f0b39683-d998-4764-992b-dfe6c93c55ad" />

### Model Summary
<img width="836" height="172" alt="image" src="https://github.com/user-attachments/assets/14c742c8-93b7-4e57-a560-42b44368dcc8" />

### Training loss
<img width="827" height="160" alt="image" src="https://github.com/user-attachments/assets/c4acc51b-76c3-4af1-9ec5-d8894ef5b972" />

## Original vs Noisy Vs Reconstructed Image
<img width="842" height="315" alt="image" src="https://github.com/user-attachments/assets/a6ca4ceb-2383-48b2-987e-4e89382a3a0e" />

## RESULT
Thus, a Denoising Autoencoder was successfully developed and trained using PyTorch and the MNIST dataset. The model learned to remove noise from handwritten digit images and reconstruct clearer images. The decreasing training loss demonstrates successful learning and image reconstruction.
