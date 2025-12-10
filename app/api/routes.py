# File: Pneumonia_Predictor-V1_0_3/app/api/routes.py (UPDATED & TEMPORARILY DISABLED METRICS)

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from starlette.responses import JSONResponse
from app.ml.predictor import predict_full_pipeline
from app.ml.database import save_prediction_feedback, get_performance_metrics, get_image_details 

router = APIRouter()

# --- Health Check Endpoint ---
@router.get("/health")
def health_check():
    """Simple health check to ensure the API is running."""
    return {"status": "ok", "service": "Pneumonia Predictor V4"}

# --- Main Prediction Endpoint ---
@router.post("/predict/pneumonia")
async def predict_pneumonia(
    file: UploadFile = File(..., description="The Chest X-ray image file."),
    user_ground_truth: str = Form(..., description="User's ground truth: PNEUMONIA, NORMAL, or N/A.")
):
    """
    Runs the two-stage prediction pipeline (Screening -> Diagnosis) and logs the results.
    """
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG and PNG are supported.")

    try:
        # Read the file content
        image_bytes = await file.read()
        
        # Run the prediction pipeline
        result = predict_full_pipeline(image_bytes, file.filename, user_ground_truth)

        # Handle the two possible success states from the predictor
        if result['img_classifier_status'] == 'REJECTED':
            # Status 202: Image was filtered out
            return JSONResponse(status_code=202, content={
                "message": result['message'],
                "screening_confidence": result['screening_confidence_other']
            })
        
        else: # Status 200: Image was ACCEPTED and diagnosed
            return JSONResponse(status_code=200, content={
                "disclaimer": result['disclaimer'],
                "prediction": result['pneumonia_model_result'],
                "confidence_scores": {
                    "NORMAL": result['pneumonia_model_conf_normal'],
                    "PNEUMONIA": result['pneumonia_model_conf_pneumo'],
                },
                "screening_confidence_xray": result['screening_confidence_xray'],
            })
        
    except Exception as e:
        print(f"Prediction error: {e}")
        # Log the detailed exception for debugging purposes
        raise HTTPException(status_code=500, detail=f"Internal server error during prediction pipeline: {e}")


# --- Performance & Data Endpoints (TEMPORARILY DISABLED) ---

# NOTE: These endpoints are temporarily disabled because the underlying Firestore querying 
# logic is complex and must be rewritten separately. They will be re-enabled later.

@router.get("/metrics/performance")
def get_performance_data(
    group_by_status: bool = Query(True, description="Set to True to group by screening status (default).")
):
    """
    Retrieves overall performance metrics (total uploads) and detailed TP/TN/FP/FN counts.
    """
    # The Firestore implementation for this aggregation is complex, disabling for now.
    raise HTTPException(status_code=501, detail="Metrics endpoint temporarily disabled during DB migration.")

@router.get("/metrics/misclassified_images")
def get_misclassified_images(
    category: str = Query(..., description="The misclassification category (FP or FN).")
):
    """
    Retrieves details (timestamp, filename, prediction) of misclassified images.
    """
    # The Firestore implementation for this complex query is being developed, disabling for now.
    raise HTTPException(status_code=501, detail="Misclassified images endpoint temporarily disabled during DB migration.")