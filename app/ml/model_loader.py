# File: Pneumonia_predictor/app/ml/model_loader.py

import torch
import torch.nn as nn
from torchvision import models
from app.core.config import MODEL_WEIGHTS_PATH, DEVICE

def initialize_v4_model(device):
    """Initializes the ResNet18 architecture for the Pneumonia Classifier (V4)."""
    # Load ResNet18 with pre-trained ImageNet weights
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Freeze all parameters (as per V4 training)
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer 
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5), 
        nn.Linear(num_ftrs, 2)
    )
    return model.to(device)

def load_pneumonia_model():
    """Loads the Pneumonia model structure and state dict."""
    model = initialize_v4_model(DEVICE)
    try:
        # Load weights using the path from app.core.config
        model.load_state_dict(
            torch.load(MODEL_WEIGHTS_PATH, map_location=torch.device(DEVICE))
        )
        model.eval() 
        print(f"INFO: Pneumonia Model V4 loaded successfully from {MODEL_WEIGHTS_PATH}")
        return model
    except FileNotFoundError:
        print(f"ERROR: Pneumonia weights file not found at {MODEL_WEIGHTS_PATH}. Check file path.")
        return None
    except Exception as e:
        print(f"ERROR: Failed to load Pneumonia model weights. {e}")
        return None

# Global instance: This executes ONCE when the module is imported
LOADED_PNEUMONIA_MODEL = load_pneumonia_model()