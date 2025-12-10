import streamlit as st
import requests
from PIL import Image
from io import BytesIO
from urllib.parse import urljoin 
import pandas as pd
import altair as alt # Used for the multi-colored performance chart

# --- CONFIGURATION (IMPORTANT) ---
# Base URL for the FastAPI service
BASE_API_URL = "http://127.0.0.1:8000" 
PREDICT_ENDPOINT = "/predict/pneumonia" 

st.set_page_config(page_title="Pneumonia Classifier V4 (Pipeline)", layout="wide")
st.title("🩺 Chest X-ray Pneumonia Classifier (Beta Version)")
st.subheader("⚠️ MEDICAL DISCLAIMER: This is a beta version of A.I based pneumonia detection system. It can only be used for educational and testing purposes as of now. Please do not consider it a medically reliable version or make any medical decisions based on this during this trial phase.")

# Initialize Session State to store the metrics data for the dashboard
if 'metrics_data' not in st.session_state:
    st.session_state['metrics_data'] = None

# --- Sidebar for User Input (Data Collection) ---
st.sidebar.title("Data Collection: Your Classification")
st.sidebar.markdown(
    "**Required:** Please classify the image yourself (**Pneumonia** or **Normal**) *before* running prediction. "
    "This feedback is saved as the 'Ground Truth'."
)
user_classification = st.sidebar.selectbox(
    "Your Ground Truth Classification:", 
    options=["N/A", "PNEUMONIA", "NORMAL"],
    index=0
)
st.sidebar.markdown("---")

uploaded_file = st.file_uploader("Choose a Chest X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Display Image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    st.markdown("---")
    
    # Prepare data for POST request
    file_bytes = uploaded_file.getvalue()
    files = {'file': (uploaded_file.name, file_bytes, uploaded_file.type)}
    data = {'user_ground_truth': user_classification}
    
    # Construct the full API URL
    API_URL = urljoin(BASE_API_URL, PREDICT_ENDPOINT)
    
    # --- Prediction Button ---
    if st.button('Run Prediction Pipeline'):
        
        # 1. Mandatory Dropdown Check
        if user_classification == "N/A":
            st.error("🛑 **Validation Error:** Please select your Ground Truth Classification (PNEUMONIA or NORMAL) in the sidebar before proceeding.")
            st.stop()
        
        with st.spinner('Running Two-Stage Analysis (Screening -> Diagnosis)...'):
            try:
                # 2. Call the FastAPI endpoint
                response = requests.post(API_URL, files=files, data=data)
                
                # 3. Handle Status Codes and Results
                
                # --- CASE A: IMAGE REJECTED (Status 202) ---
                if response.status_code == 202: 
                    result = response.json()
                    st.error(f"❌ Image Filtered: Ambiguous Input")
                    st.markdown(f"**Rejection Reason:** {result['message']}")
                    st.info(f"Screening Model Max Confidence: {result['screening_confidence']:.2f}")

                # --- CASE B: IMAGE ACCEPTED AND DIAGNOSED (Status 200) ---
                elif response.status_code == 200:
                    result = response.json()
                    
                    st.success("✅ Analysis Complete: Clear Chest X-ray Found and Diagnosed.")
                    
                    # Display Disclaimer
                    st.warning(
                        f"**⚠️ MEDICAL DISCLAIMER:** {result.get('disclaimer', 'Results must not be considered valid from a medical point of view.')}"
                    )
                    st.markdown("---")
                    
                    # Display Diagnosis Results
                    prediction_class = result['prediction']
                    conf_data = result['confidence_scores']
                    
                    final_conf = max(conf_data['NORMAL'], conf_data['PNEUMONIA'])
                    
                    st.metric(label="Final AI Diagnosis", 
                              value=prediction_class, 
                              delta=f"{final_conf * 100:.2f}% Confidence")

                    st.subheader("Confidence Scores (Pneumonia Classifier)")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("NORMAL Probability", f"{conf_data['NORMAL'] * 100:.2f}%")
                    col2.metric("PNEUMONIA Probability", f"{conf_data['PNEUMONIA'] * 100:.2f}%")
                    col3.info(f"Screening Confidence (Is Xray): {result['screening_confidence_xray']:.2f}")

                # --- CASE C: GENERAL API ERROR ---
                else:
                    st.error(f"API Error ({response.status_code}): {response.json().get('detail', response.text)}")

            except requests.exceptions.ConnectionError:
                st.error("Connection Error: Could not connect to the FastAPI service. Ensure the API is running and the URL is correct.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

# -------------------------------------------------------------
# ## 📈 Performance Monitoring Dashboard
# -------------------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.title("App Metrics")

# Logic to fetch data and store it in session state
if st.sidebar.button("Fetch Real-time Performance Data"):
    METRICS_URL = urljoin(BASE_API_URL, "/metrics/performance")
    try:
        with st.spinner('Fetching data...'):
            metrics_response = requests.get(METRICS_URL)
            metrics_response.raise_for_status()
            # Store data in session state for persistence across runs
            st.session_state['metrics_data'] = metrics_response.json()
            st.success("Metrics data loaded successfully!")
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Could not connect to the FastAPI service.")
    except Exception as e:
        st.error(f"An unexpected error occurred while fetching metrics: {e}")

# Only run the dashboard display if data exists in the session state
if st.session_state['metrics_data']:
    data = st.session_state['metrics_data']
    st.header("📊 Real-time Model Performance Dashboard")
    
    # --- 1. General Stats ---
    st.subheader("General Upload Statistics")
    total_uploaded = data["total_uploaded"]
    st.metric("Total Images Uploaded to System", total_uploaded)
    
    # --- 2. Screening Status Breakdown ---
    if data["screening_status_breakdown"]:
        st.markdown("##### Screening Status Breakdown")
        df_status = pd.DataFrame(
            list(data["screening_status_breakdown"].items()),
            columns=["Status", "Count"]
        ).set_index('Status')
        st.bar_chart(df_status)


    # --- 3. TP/TN/FP/FN Metrics (Interactive Chart) ---
    st.subheader("Classification Performance Metrics (User Feedback vs. Model)")
    metrics = data["performance_metrics"]
    
    # Convert to DataFrame and prepare for Altair plotting
    metrics_df = pd.DataFrame(metrics, index=['Count']).T.reset_index()
    metrics_df.columns = ["Metric", "Count"]
    metrics_df = metrics_df[metrics_df['Metric'].isin(['TP', 'TN', 'FP', 'FN'])]

    st.info(f"Total Classified Images (Accepted by Model, with User Input): **{metrics['total_classified']}**")

    # Interactive Multiselect for Chart (Stable due to Session State)
    selected_metrics = st.multiselect(
        "Select Metrics to Display:",
        options=['TP', 'TN', 'FP', 'FN'],
        default=['TP', 'TN', 'FP', 'FN'],
        key='metric_select'
    )
    
    chart_data = metrics_df[metrics_df['Metric'].isin(selected_metrics)]

    if not chart_data.empty:
        # Altair chart for multi-colored bars
        chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X('Metric', sort=selected_metrics),
            y=alt.Y('Count'),
            color=alt.Color('Metric', 
                            legend=alt.Legend(title="Performance Metric"),
                            # Define custom colors: Green, Blue, Red, Yellow
                            scale=alt.Scale(domain=['TP', 'TN', 'FP', 'FN'], 
                                            range=['#34A853', '#4285F4', '#EA4335', '#FBBC05'])), 
            tooltip=['Metric', 'Count']
        ).properties(
            title="Model Confusion Matrix Breakdown"
        ).interactive()

        st.altair_chart(chart, use_container_width=True)
    else:
        st.write("Select at least one metric to display the chart.")
        
    st.markdown("---")

    # --- 4. Misclassified Images Section (FP & FN Images) ---
    st.subheader("🔍 Misclassified Images (FP & FN)")

    # Selectbox for category selection (Stable due to Session State)
    misclassified_tab = st.selectbox(
        "Select Misclassification Type to View Images:",
        options=["False Positives (FP)", "False Negatives (FN)"],
        key='misclassified_select'
    )
    
    category_short = "FP" if "Positive" in misclassified_tab else "FN"
    
    MISCLASSIFIED_URL = urljoin(BASE_API_URL, "/metrics/misclassified_images")
    
    try:
        # Fetch misclassified images based on the selected category
        image_response = requests.get(MISCLASSIFIED_URL, params={'category': category_short})
        image_response.raise_for_status()
        image_data = image_response.json()
        
        if image_data:
            st.markdown(f"**Found {len(image_data)} {category_short} Records:**")
            
            misclassified_df = pd.DataFrame(image_data)
            
            # Select and rename columns for clean display
            display_df = misclassified_df[[
                'timestamp', 
                'image_filename', 
                'user_ground_truth', 
                'pneumonia_model_result',
                'pneumonia_model_conf_normal',
                'pneumonia_model_conf_pneumo'
            ]].rename(columns={
                'image_filename': 'File ID',
                'user_ground_truth': 'User Said',
                'pneumonia_model_result': 'Model Said',
                'pneumonia_model_conf_normal': 'Conf (Normal)',
                'pneumonia_model_conf_pneumo': 'Conf (Pneumo)'
            })
            
            # Format confidence scores
            display_df['Conf (Normal)'] = (display_df['Conf (Normal)'] * 100).map('{:.2f}%'.format)
            display_df['Conf (Pneumo)'] = (display_df['Conf (Pneumo)'] * 100).map('{:.2f}%'.format)
            
            st.dataframe(display_df, use_container_width=True)
            st.caption("To view the image, you would need to look up the File ID in your dedicated storage system.")

        else:
            st.info(f"No **{category_short}** misclassified images found in the database yet.")
    
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching misclassified images for {category_short}: {e}")