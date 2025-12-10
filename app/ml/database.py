# # File: Pneumonia_predictor/app/ml/database.py (CORRECTED)

# import sqlite3
# import os

# # Define the database path relative to the module
# DB_PATH = os.path.join(os.path.dirname(__file__), 'app_feedback.db')

# def initialize_db():
#     """Creates the database table if it does not exist, capturing all pipeline results."""
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
#     cursor.execute("""
#         CREATE TABLE IF NOT EXISTS Screening_Feedback (
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
#             image_filename TEXT NOT NULL,
            
#             -- Model 1 (Screening) Results 
#             img_classifier_status TEXT NOT NULL,
#             img_classifier_conf REAL,
            
#             -- Model 2 (Pneumonia) Results
#             pneumonia_model_result TEXT,
#             pneumonia_model_conf_normal REAL,
#             pneumonia_model_conf_pneumo REAL,

#             -- User Feedback 
#             user_ground_truth TEXT
#         )
#     """)
#     conn.commit()
#     conn.close()

# # Run initialization once on startup
# initialize_db()


# def save_prediction_feedback(filename, screening_status, screening_conf, pneumonia_result=None, 
#                              conf_normal=None, conf_pneumo=None, user_ground_truth=None):
#     """Saves the comprehensive result of the prediction pipeline and user feedback to the database."""
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
    
#     cursor.execute("""
#         INSERT INTO Screening_Feedback 
#         (image_filename, img_classifier_status, img_classifier_conf, 
#          pneumonia_model_result, pneumonia_model_conf_normal, pneumonia_model_conf_pneumo, user_ground_truth)
#         VALUES (?, ?, ?, ?, ?, ?, ?)
#     """, (
#         filename, screening_status, screening_conf,
#         pneumonia_result, conf_normal, conf_pneumo, user_ground_truth
#     ))
    
#     conn.commit()
#     conn.close()
    
#     print(f"DB: Feedback saved for image {filename} with status {screening_status}.")


# # File: Pneumonia_predictor/app/ml/database.py (UPDATED WITH NEW FUNCTIONS)

# # ... (existing imports, DB_PATH, initialize_db, save_prediction_feedback functions) ...

# def get_performance_metrics(group_by_status=True):
#     """
#     Calculates total image uploads and TP/TN/FP/FN counts based on 
#     user_ground_truth vs. pneumonia_model_result.
#     """
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
    
#     # 1. Total Images Uploaded (Any status, including rejections)
#     cursor.execute("SELECT COUNT(*) FROM Screening_Feedback")
#     total_uploaded = cursor.fetchone()[0]
    
#     # 2. Screening Status Breakdown (if requested)
#     status_breakdown = {}
#     if group_by_status:
#         cursor.execute("SELECT img_classifier_status, COUNT(*) FROM Screening_Feedback GROUP BY img_classifier_status")
#         status_breakdown = dict(cursor.fetchall())
        
#     # 3. TP/TN/FP/FN Metrics (Only on ACCEPTED images with valid user feedback)
    
#     # Define a CASE statement to determine the outcome for each accepted record
#     # PNEUMONIA is considered the POSITIVE class. NORMAL is NEGATIVE.
#     case_query = """
#         CASE 
#             WHEN user_ground_truth = 'PNEUMONIA' AND pneumonia_model_result = 'PNEUMONIA' THEN 'TP'
#             WHEN user_ground_truth = 'NORMAL' AND pneumonia_model_result = 'NORMAL' THEN 'TN'
#             WHEN user_ground_truth = 'NORMAL' AND pneumonia_model_result = 'PNEUMONIA' THEN 'FP'
#             WHEN user_ground_truth = 'PNEUMONIA' AND pneumonia_model_result = 'NORMAL' THEN 'FN'
#             ELSE 'OTHER' 
#         END AS metric_type
#     """
    
#     # Count the metrics
#     metrics_query = f"""
#         SELECT {case_query}, COUNT(*) 
#         FROM Screening_Feedback 
#         WHERE img_classifier_status = 'ACCEPTED' AND user_ground_truth IN ('PNEUMONIA', 'NORMAL')
#         GROUP BY metric_type
#     """
#     cursor.execute(metrics_query)
#     metrics_raw = dict(cursor.fetchall())
    
#     conn.close()
    
#     # Format the results
#     metrics = {
#         "TP": metrics_raw.get("TP", 0),
#         "TN": metrics_raw.get("TN", 0),
#         "FP": metrics_raw.get("FP", 0),
#         "FN": metrics_raw.get("FN", 0),
#         "total_classified": metrics_raw.get("TP", 0) + metrics_raw.get("TN", 0) + metrics_raw.get("FP", 0) + metrics_raw.get("FN", 0)
#     }
    
#     return {
#         "total_uploaded": total_uploaded,
#         "screening_status_breakdown": status_breakdown,
#         "performance_metrics": metrics
#     }


# def get_image_details(category: str):
#     """
#     Retrieves details of misclassified images (FP or FN).
#     The image filename is used as a placeholder for the image itself.
#     """
#     if category == "FP":
#         # False Positive: User said Normal (Negative), Model said Pneumonia (Positive)
#         where_clause = "user_ground_truth = 'NORMAL' AND pneumonia_model_result = 'PNEUMONIA'"
#     elif category == "FN":
#         # False Negative: User said Pneumonia (Positive), Model said Normal (Negative)
#         where_clause = "user_ground_truth = 'PNEUMONIA' AND pneumonia_model_result = 'NORMAL'"
#     else:
#         return [] # Should be guarded by the API, but safe to check here
        
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
    
#     query = f"""
#         SELECT 
#             timestamp, 
#             image_filename, 
#             pneumonia_model_conf_normal, 
#             pneumonia_model_conf_pneumo, 
#             user_ground_truth,
#             pneumonia_model_result
#         FROM Screening_Feedback
#         WHERE {where_clause} AND img_classifier_status = 'ACCEPTED'
#         ORDER BY timestamp DESC
#     """
#     cursor.execute(query)
    
#     columns = [desc[0] for desc in cursor.description]
#     results = [dict(zip(columns, row)) for row in cursor.fetchall()]
    
#     conn.close()
#     return results


# -------------------------------------------------------------------------------------------------------------------------
                                        # New code for Friestore Database
# -------------------------------------------------------------------------------------------------------------------------

# File: Pneumonia_Predictor-V1_0_3/app/ml/database.py (REWRITTEN for Cloud Firestore)

# We only need firestore from the Google Cloud SDK
from google.cloud import firestore
import os

# --- Configuration ---
FEEDBACK_COLLECTION = 'Screening_Feedback_V4' # The name of the collection (like a table)
db = None # Initialize global client as None

# --- Client Initialization ---
def initialize_firestore_client():
    """Initializes the Firestore client. This runs once on startup."""
    global db
    if db is not None:
        return # Already initialized

    try:
        # 1. Initialization: This uses the credentials provided by the cloud environment 
        # (Cloud Run service account) or your local gcloud login.
        db = firestore.Client()
        print("INFO: Cloud Firestore client initialized successfully.")
    except Exception as e:
        # Print a warning but allow the API to start. Data logging will be disabled.
        print(f"WARNING: Could not initialize Firestore client. DB saving will be skipped: {e}")
        db = None

# Run initialization when the module is loaded
initialize_firestore_client()

# --- Data Saving Function ---

def save_prediction_feedback(filename, screening_status, screening_conf, pneumonia_result=None, 
                             conf_normal=None, conf_pneumo=None, user_ground_truth=None):
    """Saves the comprehensive result as a new document in the Firestore collection."""
    
    if db is None:
        print("ERROR: Firestore client is not available. Skipping DB save.")
        return

    # Prepare the document data (equivalent to a row in the SQL table)
    data = {
        "timestamp": firestore.SERVER_TIMESTAMP, # Use server timestamp for accuracy
        "image_filename": filename,
        "img_classifier_status": screening_status,
        "img_classifier_conf": screening_conf,
        "pneumonia_model_result": pneumonia_result,
        "pneumonia_model_conf_normal": conf_normal,
        "pneumonia_model_conf_pneumo": conf_pneumo,
        "user_ground_truth": user_ground_truth
    }
    
    try:
        # Add the document to the collection, Firestore handles the ID
        db.collection(FEEDBACK_COLLECTION).add(data)
        print(f"DB: Feedback saved to Firestore for image {filename} with status {screening_status}.")
    except Exception as e:
        print(f"ERROR: Failed to save data to Firestore: {e}")

# --- Metrics Functions (Temporarily Commented Out) ---

# IMPORTANT: These functions must be completely rewritten for Firestore querying, 
# which is complex. For now, we will disable them to allow the core API to deploy.

def get_performance_metrics(group_by_status=True):
    """Returns dummy data if not implemented yet."""
    print("WARNING: get_performance_metrics is disabled/unimplemented for Firestore.")
    return {
        "total_uploaded": 0,
        "screening_status_breakdown": {"ACCEPTED": 0, "REJECTED": 0},
        "performance_metrics": {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "total_classified": 0}
    }


def get_image_details(category: str):
    """Returns dummy data if not implemented yet."""
    print(f"WARNING: get_image_details for {category} is disabled/unimplemented for Firestore.")
    return []
