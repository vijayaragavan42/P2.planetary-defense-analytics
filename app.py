
import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🌌",
    layout="wide"
)

st.title("🌌 Planetary Defense Analytics")
st.subheader("Asteroid Classification and Diameter Prediction")

st.write(
    "Enter asteroid physical and orbital parameters "
    "to analyze its potential hazard and estimate its diameter."
)


# --------------------------------------------------
# 2. MODEL FILE PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASSIFICATION_MODEL_PATH = os.path.join(
    MODEL_DIR, "final_classification_model.pkl"
)

REGRESSION_MODEL_PATH = os.path.join(
    MODEL_DIR, "final_regression_model.pkl"
)


# --------------------------------------------------
# 3. LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    classification_model = joblib.load(
        CLASSIFICATION_MODEL_PATH
    )

    regression_model = joblib.load(
        REGRESSION_MODEL_PATH
    )

    return classification_model, regression_model


try:

    if not os.path.exists(CLASSIFICATION_MODEL_PATH):
        raise FileNotFoundError(
            f"Classification model not found: {CLASSIFICATION_MODEL_PATH}"
        )

    if not os.path.exists(REGRESSION_MODEL_PATH):
        raise FileNotFoundError(
            f"Regression model not found: {REGRESSION_MODEL_PATH}"
        )

    classification_model, regression_model = load_models()

    st.success("Both Machine Learning Models Loaded Successfully!")

except Exception as error:

    st.error(f"Model Loading Error: {error}")
    st.stop()


# --------------------------------------------------
# 4. INPUT FORM
# --------------------------------------------------

st.header("🪨 Asteroid Input Parameters")

with st.form("asteroid_prediction_form"):

    st.subheader("Physical Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:
        H = st.number_input(
            "Absolute Magnitude (H)",
            min_value=-5.0,
            max_value=35.0,
            value=14.2
        )

    with col2:
        albedo = st.number_input(
            "Albedo",
            min_value=0.0,
            max_value=1.0,
            value=0.15
        )

    with col3:
        a = st.number_input(
            "Semi-major Axis (a)",
            min_value=0.001,
            value=2.5
        )

    st.subheader("Orbital Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:
        epoch = st.number_input(
            "Epoch",
            value=2460000.5
        )

        e = st.number_input(
            "Eccentricity (e)",
            min_value=0.0,
            value=0.15
        )

        i = st.number_input(
            "Inclination (i) in degrees",
            min_value=0.0,
            max_value=180.0,
            value=10.0
        )

        n = st.number_input(
            "Mean Motion (n)",
            min_value=0.0,
            value=0.25
        )

    with col2:
        tp = st.number_input(
            "Time of Perihelion (tp)",
            value=2460000.0
        )

        per = st.number_input(
            "Orbital Period (per)",
            min_value=0.001,
            value=1400.0
        )

        rms = st.number_input(
            "RMS",
            min_value=0.0,
            value=0.5
        )

    with col3:
        om = st.number_input(
            "Longitude of Ascending Node (om)",
            min_value=0.0,
            max_value=360.0,
            value=80.0
        )

        w = st.number_input(
            "Argument of Perihelion (w)",
            min_value=0.0,
            max_value=360.0,
            value=150.0
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            min_value=0.0,
            max_value=360.0,
            value=120.0
        )

    submitted = st.form_submit_button(
        "🚀 Predict Asteroid Properties",
        use_container_width=True
    )


# --------------------------------------------------
# 5. INPUT VALIDATION
# --------------------------------------------------

if submitted:

    errors = []

    if not 0 <= albedo <= 1:
        errors.append("Albedo must be between 0 and 1.")

    if a <= 0:
        errors.append("Semi-major axis must be greater than 0.")

    if e < 0:
        errors.append("Eccentricity cannot be negative.")

    if n < 0:
        errors.append("Mean motion cannot be negative.")

    if per <= 0:
        errors.append("Orbital period must be greater than 0.")

    if rms < 0:
        errors.append("RMS cannot be negative.")

    if not 0 <= i <= 180:
        errors.append("Inclination must be between 0 and 180 degrees.")

    for angle_name, angle_value in [
        ("om", om),
        ("w", w),
        ("ma", ma)
    ]:
        if not 0 <= angle_value <= 360:
            errors.append(
                f"{angle_name} must be between 0 and 360 degrees."
            )

    if errors:

        for error in errors:
            st.error(error)

    else:

        try:

            # ------------------------------------------
            # 6. CYCLIC FEATURE ENGINEERING
            # ------------------------------------------

            om_rad = np.deg2rad(om)
            w_rad = np.deg2rad(w)
            ma_rad = np.deg2rad(ma)

            classification_input = pd.DataFrame([{
                "H": H,
                "epoch": epoch,
                "e": e,
                "a": a,
                "i": i,
                "n": n,
                "tp": tp,
                "per": per,
                "rms": rms,
                "om_sin": np.sin(om_rad),
                "om_cos": np.cos(om_rad),
                "w_sin": np.sin(w_rad),
                "w_cos": np.cos(w_rad),
                "ma_sin": np.sin(ma_rad),
                "ma_cos": np.cos(ma_rad)
            }])

            classification_input = classification_input[[
                "H", "epoch", "e", "a", "i",
                "n", "tp", "per", "rms",
                "om_sin", "om_cos",
                "w_sin", "w_cos",
                "ma_sin", "ma_cos"
            ]]

            # ------------------------------------------
            # 7. CLASSIFICATION PREDICTION
            # ------------------------------------------

            pha_prediction = classification_model.predict(
                classification_input
            )[0]

            pha_probabilities = classification_model.predict_proba(
                classification_input
            )[0]

            classes = list(classification_model.classes_)

            positive_index = classes.index("Y")

            pha_probability = pha_probabilities[
                positive_index
            ] * 100

            # ------------------------------------------
            # 8. REGRESSION PREDICTION
            # ------------------------------------------

            regression_input = pd.DataFrame([{
                "H": H,
                "albedo": albedo,
                "a": a
            }])

            regression_input = regression_input[
                ["H", "albedo", "a"]
            ]

            diameter_prediction = regression_model.predict(
                regression_input
            )[0]

            # ------------------------------------------
            # 9. DISPLAY RESULTS
            # ------------------------------------------

            st.divider()

            st.header("📊 Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.subheader("PHA Classification")

                if pha_prediction == "Y":

                    st.error("⚠️ Potentially Hazardous Asteroid (PHA)")

                else:

                    st.success("✅ Not Classified as PHA")

                st.metric(
                    "PHA Probability",
                    f"{pha_probability:.2f}%"
                )

            with result_col2:

                st.subheader("Diameter Prediction")

                st.metric(
                    "Predicted Diameter",
                    f"{diameter_prediction:.3f} km"
                )

            st.info(
                "These are machine learning model predictions, "
                "not official NASA hazard assessments."
            )

        except Exception as error:

            st.error(f"Prediction Error: {error}")


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Planetary Defense Analytics | "
    "Random Forest Classification and Regression Models"
)
