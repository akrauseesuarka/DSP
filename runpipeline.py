# run_pipeline.py

import os
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

# Import your PDF extraction function from your pdfreading module
from pdfreading import extract_images_from_pdf


# 1. CNN Architecture (must match training.py exactly)
class CNN(nn.Module):

  def __init__(self, num_classes):
    super(CNN, self).__init__()
    self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
    self.pool = nn.MaxPool2d(2, 2)
    self.fc1 = nn.Linear(32 * 14 * 14, num_classes)

  def forward(self, x):
    x = self.pool(F.relu(self.conv1(x)))
    x = x.view(-1, 32 * 14 * 14)
    x = self.fc1(x)
    return x


# 2. Transform pipeline matching training
inference_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def main():
  #extract pages from a sample PDF
  pdf_filename = "handwritten_notes.pdf"  # Replace with your actual PDF filename

  if not os.path.exists(pdf_filename):
    print(f"PDF file '{pdf_filename}' not found. Please add a test PDF.")
    return

  print("Extracting pages from PDF...")
  extracted_image_paths = extract_images_from_pdf(pdf_filename)

  
  # Load the trained model weights
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = CNN(num_classes=416)
  model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
  model.to(device)
  model.eval()

  print("Running inference on extracted pages...")

  #Run inference on each extracted page image
  for img_path in extracted_image_paths:
    image = Image.open(img_path).convert("L")
    tensor_image = inference_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
      outputs = model(tensor_image)
      _, predicted_class = torch.max(outputs, 1)

    print(
        f"Image: {os.path.basename(img_path)} ---> Predicted Class ID:"
        f" {predicted_class.item()}"
    )


if __name__ == "__main__":
  main()