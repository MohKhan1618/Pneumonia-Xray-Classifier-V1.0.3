# File: Pneumonia_predictor/app/ml/screening_pipeline.py

import torch
from torchvision import transforms
from PIL import Image
import io
import os
# Relative import for the model structure
from .image_classifier_model import initialize_image_classifier_model
# Absolute import for the device config
from app.core.config import DEVICE 

# --- CONFIGURATION ---
CONFIDENCE_THRESHOLD = 0.80 # The specified threshold for acceptance
REJECTION_MESSAGE = (
    "This seems to be a highly ambiguous image and our model only accepts clear chest-xray images. "
    "Please provide a clear chest-xray image in .jpg, .jpeg, or .png format."
)

# --- GLOBAL MODEL INITIALIZATION ---
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "models", "binary_xray_classifier_V2.pth")
IMAGE_CLASSIFIER_MODEL = initialize_image_classifier_model(WEIGHTS_PATH)


# --- PREDICTION TRANSFORM ---
PREDICT_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def classify_image_for_screening(image_path_or_bytes):
    """
    Screens an input image using Model 1 to determine if it is a clear Chest X-ray.

    Returns:
        dict: {status, max_confidence, message, xray_conf}
    """
    if IMAGE_CLASSIFIER_MODEL is None:
        return "ERROR", 0.0, "Screening model failed to load on startup.", 0.0

    # 1. Image Loading and Preprocessing
    try:
        if isinstance(image_path_or_bytes, bytes):
            image = Image.open(io.BytesIO(image_path_or_bytes)).convert('RGB')
        else:
            image = Image.open(image_path_or_bytes).convert('RGB')
            
        input_tensor = PREDICT_TRANSFORM(image).unsqueeze(0).to(DEVICE)
    except Exception as e:
        return "ERROR", 0.0, f"Error processing image: {e}", 0.0

    # 2. Prediction
    with torch.no_grad():
        outputs = IMAGE_CLASSIFIER_MODEL(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        
    conf_others = probabilities[0].item()  # Class 0
    conf_xray = probabilities[1].item()   # Class 1
    
    max_confidence = max(conf_others, conf_xray)
    predicted_class_id = torch.argmax(outputs, dim=1).item()
    predicted_label = "ChestXray" if predicted_class_id == 1 else "others"
    
    
    # 3. Apply Screening Logic 
    
    # Case A: High Ambiguity (Max Confidence < 0.80)
    if max_confidence < CONFIDENCE_THRESHOLD:
        return "REJECTED_AMBIGUOUS", max_confidence, REJECTION_MESSAGE, conf_xray
    
    # Case B: Predicted as 'others' (even if confidence is high)
    if predicted_label == "others":
        return "REJECTED_OTHERS", max_confidence, REJECTION_MESSAGE, conf_xray
        
    # Case C: Accepted (Clear Chest X-ray with high confidence)
    if predicted_label == "ChestXray":
        return "ACCEPTED", max_confidence, "Image is a clear Chest X-ray.", conf_xray
        
    return "UNKNOWN", 0.0, "An unexpected classification error occurred.", 0.0