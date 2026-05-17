import streamlit as st
import pandas as pd
import joblib
import os

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Placement Prediction System",
    page_icon="🎓",
    layout="centered"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right, #141e30, #243b55);
    color: white;
}

h1 {
    text-align: center;
    color: #00FFD1;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(to right, #00FFD1, #00C9FF);
    color: black;
    border: none;
    border-radius: 12px;
    height: 3em;
    font-size: 20px;
    font-weight: bold;
}

.stButton>button:hover {
    background: linear-gradient(to right, #00C9FF, #92FE9D);
    color: black;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("🎓 Placement Prediction System")
st.markdown("### Developed by ABHAY SOLANKI")

# ---------------------------------------------------
# MODEL PATH
# ---------------------------------------------------

MODEL_PATH = "placement_model.pkl"
COLUMNS_PATH = "columns.pkl"

# ---------------------------------------------------
# CHECK FILES
# ---------------------------------------------------

if not os.path.exists(MODEL_PATH):
    st.error("❌ placement_model.pkl file not found")
    st.stop()

if not os.path.exists(COLUMNS_PATH):
    st.error("❌ columns.pkl file not found")
    st.stop()

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load(MODEL_PATH)

expected_columns = joblib.load(COLUMNS_PATH)

# ---------------------------------------------------
# DEBUG
# ---------------------------------------------------

st.success("✅ Model Loaded Successfully")

st.write("Model Features:", model.n_features_in_)

# ---------------------------------------------------
# INPUTS
# ---------------------------------------------------

st.markdown("---")

st.subheader("📋 Enter Student Details")

cgpa = st.slider(
    "CGPA",
    0.0,
    10.0,
    7.0
)

internships = st.number_input(
    "Internships",
    min_value=0,
    max_value=10,
    value=1
)

projects = st.number_input(
    "Projects",
    min_value=0,
    max_value=20,
    value=2
)

workshops = st.number_input(
    "Workshops/Certifications",
    min_value=0,
    max_value=20,
    value=1
)

aptitude_score = st.slider(
    "Aptitude Test Score",
    0,
    100,
    70
)

softskills = st.slider(
    "Soft Skills Rating",
    0,
    10,
    7
)

extracurricular = st.selectbox(
    "Extracurricular Activities",
    ["No", "Yes"]
)

placement_training = st.selectbox(
    "Placement Training",
    ["No", "Yes"]
)

ssc_marks = st.slider(
    "SSC Marks (%)",
    0,
    100,
    75
)

hsc_marks = st.slider(
    "HSC Marks (%)",
    0,
    100,
    70
)

aptitude_category = st.selectbox(
    "Aptitude Category",
    ["Low", "Medium", "High"]
)

# ---------------------------------------------------
# ENCODING
# ---------------------------------------------------

extracurricular_encoded = 1 if extracurricular == "Yes" else 0

placement_training_encoded = 1 if placement_training == "Yes" else 0

aptitude_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

aptitude_category_encoded = aptitude_map[aptitude_category]

# ---------------------------------------------------
# PREDICT
# ---------------------------------------------------

if st.button("🚀 Predict Placement"):

    # Input dictionary
    input_dict = {

        'CGPA': cgpa,
        'Internships': internships,
        'Projects': projects,
        'Workshops/Certifications': workshops,
        'AptitudeTestScore': aptitude_score,
        'SoftSkillsRating': softskills,
        'ExtracurricularActivities': extracurricular_encoded,
        'PlacementTraining': placement_training_encoded,
        'SSC_Marks': ssc_marks,
        'HSC_Marks': hsc_marks,
        'Aptitude_category': aptitude_category_encoded
    }

    # Convert to DataFrame
    data = pd.DataFrame([input_dict])

    # Match training columns
    data = data.reindex(columns=expected_columns, fill_value=0)

    # ---------------------------------------------------
    # DEBUG
    # ---------------------------------------------------

    st.write("Input Data")
    st.write(data)

    st.write("Null Values")
    st.write(data.isnull().sum())

    # ---------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------

    prediction = model.predict(data)[0]

    probabilities = model.predict_proba(data)[0]

    probability = max(probabilities) * 100

    # ---------------------------------------------------
    # RESULT
    # ---------------------------------------------------

    st.markdown("---")

    if prediction == 1 or prediction == "Placed":

        st.success("🎉 Student is likely to be PLACED")

        st.balloons()

    else:

        st.error("❌ Student is less likely to be placed")

    # ---------------------------------------------------
    # PROBABILITY
    # ---------------------------------------------------

    st.metric(
        label="Placement Probability",
        value=f"{probability:.2f}%"
    )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.markdown(
    "<center>Made with ❤️ by ABHAY SOLANKI</center>",
    unsafe_allow_html=True
)