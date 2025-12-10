from pydantic import BaseModel, Field

class ConfidenceScores(BaseModel):
    """Schema for the confidence scores of both classes."""
    NORMAL: float = Field(..., description="Probability of the image being NORMAL.", ge=0.0, le=1.0)
    PNEUMONIA: float = Field(..., description="Probability of the image being PNEUMONIA.", ge=0.0, le=1.0)

class PredictionResponse(BaseModel):
    """The final API response schema for a prediction."""
    model_version: str = Field(..., example="V4", description="The model version used for the prediction.")
    prediction: str = Field(..., example="PNEUMONIA", description="The final predicted class (NORMAL or PNEUMONIA).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="The confidence score of the predicted class.")
    probabilities: ConfidenceScores

class HealthCheckResponse(BaseModel):
    """Schema for the /healthcheck endpoint."""
    status: str = Field(..., example="OK", description="Status of the API server and model loading.")
    model_version: str