# File: Pneumonia_predictor/app/ml/image_classifier_model.py

import torch
import torch.nn as nn
from torchvision import models
from app.core.config import DEVICE

# --- CONFIGURATION ---
# DEVICE is imported from app.core.config

def initialize_image_classifier_model(weights_path):
    """Initializes ResNet-18, loads weights, and returns the model in evaluation mode."""
    # Load ResNet-18 pre-trained on ImageNet
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all layers except BN and the final FC layer (as trained)
    for name, param in model.named_parameters():
        if 'bn' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True 

    # Modify the final layer (2 output classes: others [0], ChestXray [1])
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, 2)
    )
    
    # Load the final trained weights
    try:
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        model.eval()
        print(f"Successfully loaded Image Classifier weights from: {weights_path}")
    except FileNotFoundError:
        # Use simple print/logging here since this runs on startup
        print(f"ERROR: Image Classifier weights file not found at: {weights_path}")
        return None
    except Exception as e:
        print(f"ERROR: Failed to load Image Classifier model weights: {e}")
        return None
        
    return model.to(DEVICE)