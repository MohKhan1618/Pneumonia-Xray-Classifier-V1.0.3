# File: Pneumonia_predictor/app/api/main.py

from fastapi import FastAPI
# Note: These are now relative imports since this file is inside 'app/api'
from ..api.routes import router
from ..core.config import API_TITLE, API_VERSION

# Create the FastAPI instance
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Production-grade FastAPI endpoint for Chest X-ray Pneumonia Classification (V4).",
)

# Include all the routes from routes.py
app.include_router(router)