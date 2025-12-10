# File: Pneumonia_predictor/app/ml/predictor.py

from PIL import Image
from io import BytesIO
import torch
from torchvision import transforms
import uuid 
# Relative imports for other ML modules
from .model_loader import LOADED_PNEUMONIA_MODEL, DEVICE 
from .screening_pipeline import classify_image_for_screening, REJECTION_MESSAGE
from .database import save_prediction_feedback 
# Absolute imports for config
from app.core.config import CLASS_NAMES, IMAGE_SIZE 

# Preprocessing Transform (must match validation/test set transform)
PREPROCESS_TRANSFORM = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- PNEUMONIA CLASSIFIER LOGIC (Model 2) ---

def run_pneumonia_prediction(input_tensor):
    """Feeds the preprocessed image tensor to the Pneumonia Classifier (Model 2)."""
    if LOADED_PNEUMONIA_MODEL is None:
        raise Exception("Pneumonia Model is not initialized. Check server logs.")

    with torch.no_grad():
        outputs = LOADED_PNEUMONIA_MODEL(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    
    predicted_index = torch.argmax(probabilities).item()
    
    return {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": probabilities[predicted_index].item(),
        "conf_normal": probabilities[0].item(),
        "conf_pneumo": probabilities[1].item()
    }


# --- FINAL TWO-STAGE PIPELINE FUNCTION ---

def predict_full_pipeline(image_bytes: bytes, user_ground_truth: str = "N/A"):
    """
    Runs the full two-stage ML pipeline: Screening (Model 1) -> Diagnosis (Model 2) 
    and logs all data.
    """
    
    image_id = str(uuid.uuid4())[:8] 
    filename = f"image_{image_id}.jpg"

    # --- STAGE 1: IMAGE SCREENING (Model 1) ---
    screening_status, screening_max_conf, screening_msg, xray_conf = \
        classify_image_for_screening(image_bytes)

    # --- Handle REJECTION Cases ---
    if screening_status in ["REJECTED_AMBIGUOUS", "REJECTED_OTHERS"]:
        # Save rejection status to DB (Pneumonia fields will be NULL)
        save_prediction_feedback(filename, screening_status, screening_max_conf, user_ground_truth=user_ground_truth)
        
        return {
            "status": "REJECTED",
            "message": REJECTION_MESSAGE,
            "screening_conf": screening_max_conf
        }

    # --- Handle ACCEPTED Case ---
    if screening_status == "ACCEPTED":
        # 1. Preprocess the image for Model 2 
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        input_tensor = PREPROCESS_TRANSFORM(image).unsqueeze(0).to(DEVICE)
        
        # 2. Run PNEUMONIA PREDICTION (Model 2)
        pneumonia_results = run_pneumonia_prediction(input_tensor)
        
        # 3. Save ALL results and User Feedback to DB 
        save_prediction_feedback(
            filename, 
            screening_status, 
            screening_max_conf, 
            pneumonia_results["prediction"],
            pneumonia_results["conf_normal"],
            pneumonia_results["conf_pneumo"],
            user_ground_truth 
        )
        
        # 4. Return Final Response
        return {
            "status": "ACCEPTED",
            "message": "Image accepted. Diagnosis complete.",
            "screening_conf": xray_conf,
            "pneumonia_prediction": pneumonia_results["prediction"],
            "confidence_normal": pneumonia_results["conf_normal"],
            "confidence_pneumonia": pneumonia_results["conf_pneumo"],
            "disclaimer": "This is the beta version and by no means should be considered truthful from a medical point of view. It is under a testing phase, and results must not be considered valid from a medical point of view."
        }
        
    # Default Error
    return {"status": "ERROR", "message": "An unknown pipeline error occurred.", "screening_conf": 0.0}