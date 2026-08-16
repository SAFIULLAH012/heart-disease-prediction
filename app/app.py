
import sys
from pathlib import Path

import streamlit as st

# make src/ importable when running `streamlit run app/app.py` from the
# project root
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from prediction import predict_risk  # noqa: E402

st.set_page_config(page_title="CHD Risk Predictor", page_icon="🫀", layout="centered")

st.title("🫀 10-Year CHD Risk Predictor")
st.caption(
    "Framingham Heart Study model — logistic regression, ROC-AUC 0.70 on held-out test data. "
    "Educational project, not a diagnostic tool. See the README for limitations."
)

with st.form("patient_form"):
    st.subheader("Patient information")

    col1, col2 = st.columns(2)
    with col1:
        sex = st.selectbox("Sex", ["Male", "Female"])
        age = st.number_input("Age", min_value=20, max_value=100, value=50)
        education = st.selectbox(
            "Education level", [1, 2, 3, 4],
            help="1 = some high school, 4 = college graduate (Framingham coding)"
        )
        current_smoker = st.checkbox("Current smoker")
        cigs_per_day = st.number_input(
            "Cigarettes per day", min_value=0, max_value=70, value=0,
            disabled=not current_smoker
        )
        bp_meds = st.checkbox("On blood pressure medication")

    with col2:
        prevalent_stroke = st.checkbox("History of stroke")
        prevalent_hyp = st.checkbox("Hypertensive")
        diabetes = st.checkbox("Diabetic")
        tot_chol = st.number_input("Total cholesterol (mg/dL)", min_value=100, max_value=600, value=200)
        sys_bp = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=260, value=120)
        dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=160, value=80)

    bmi = st.number_input("BMI", min_value=12.0, max_value=60.0, value=25.0, step=0.1)
    heart_rate = st.number_input("Resting heart rate (bpm)", min_value=40, max_value=160, value=75)
    glucose = st.number_input("Glucose (mg/dL)", min_value=40, max_value=400, value=80)

    submitted = st.form_submit_button("Predict CHD risk")

if submitted:
    patient = {
        "male": 1 if sex == "Male" else 0,
        "age": age,
        "education": education,
        "currentSmoker": int(current_smoker),
        "cigsPerDay": cigs_per_day if current_smoker else 0,
        "BPMeds": int(bp_meds),
        "prevalentStroke": int(prevalent_stroke),
        "prevalentHyp": int(prevalent_hyp),
        "diabetes": int(diabetes),
        "totChol": tot_chol,
        "sysBP": sys_bp,
        "diaBP": dia_bp,
        "BMI": bmi,
        "heartRate": heart_rate,
        "glucose": glucose,
    }

    result = predict_risk(patient)

    st.divider()
    st.subheader("Result")

    risk_colors = {"low": "green", "moderate": "orange", "high": "red"}
    band = result["risk_band"]
    st.markdown(
        f"**Predicted 10-year CHD probability:** "
        f":{risk_colors[band]}[{result['chd_probability']:.1%}] — "
        f":{risk_colors[band]}[**{band.upper()} risk band**]"
    )
    st.progress(min(result["chd_probability"], 1.0))

    st.warning(
        "Reminder: precision on the test set is ~25%. Most patients flagged "
        "high-risk here will NOT develop CHD in 10 years. This reflects the "
        "known ceiling of the Framingham feature set (max correlation with "
        "target ≈ 0.225), not a modeling failure. Do not treat this as a "
        "clinical result.",
        icon="⚠️",
    )
