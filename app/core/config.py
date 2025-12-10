# File: Pneumonia_predictor/app/core/config.py

import os

# Get the directory of the current file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Navigate up to the root, then into ml/models
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))


# --- Model Configuration ---
MODEL_VERSION = "V4"
# Path to weights relative to the root project folder
MODEL_WEIGHTS_PATH = os.path.join(ROOT_DIR, "app", "ml", "models", "pneumonia_classifier_v4_optimized_on_full_batch.pth")
CLASS_NAMES = ['NORMAL', 'PNEUMONIA']
IMAGE_SIZE = (224, 224)
DEVICE = "cpu" # Enforced CPU for Free Tier deployment

# --- API Configuration ---
API_TITLE = "Pneumonia Classification API (V4)"
API_VERSION = "1.0.0"