import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost

# โหลดโมเดล
model = pickle.load(open("model888.pkl", "rb"))

st.set_page_config(page_title="AKI Prediction", layout="wide")
st.title("Acute Kidney Injury (AKI) Prediction after Thoracic Surgery")
st.write("กรอกข้อมูลผู้ป่วยเพื่อทำนายความเสี่ยงการเกิด AKI ภายหลังการผ่าตัดทรวงอก")

# --- CONFIG (threshold ) ---
LOW_RISK_TH = 0.10      # < 10% → Low
HIGH_RISK_TH = 0.25     # ≥ 25% → High

# ฟังก์ชันเข้ารหัส
def yesno(v): return 1 if v == "Yes" else 0

# --- Input Form ---
with st.form("input_form"):
    st.subheader("Patient Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        Age = st.number_input("Age (ปี)", 0, 120, 55)
        ASA_recode = st.number_input("ASA_recode", 1, 5, 2)
        Emer_surg = st.selectbox("Emergency surgery", ["No", "Yes"])
        BW = st.number_input("Body Weight (kg)", 30.0, 200.0, 65.0)
        Height = st.number_input("Height (cm)", 100.0, 210.0, 165.0)
        BMI_corrected = st.number_input("BMI_corrected", 10.0, 40.0, 23.5)
        HT = st.selectbox("Hypertension", ["No", "Yes"])
        DM = st.selectbox("Diabetes Mellitus", ["No", "Yes"])
        CVD = st.selectbox("CVD", ["No", "Yes"])
        CAD = st.selectbox("CAD", ["No", "Yes"])
        Diuretics = st.selectbox("Diuretics", ["No", "Yes"])
        ARB = st.selectbox("ARB", ["No", "Yes"])

    with c2:
        Dur_sx = st.number_input("Duration of Surgery (min)", 0, 1000, 150)
        Total_HES_ml = st.number_input("HES (ml)", 0, 2000, 0)
        Total_blood_ml = st.number_input("Blood (ml)", 0, 5000, 0)
        Fluid_ml = st.number_input("Total Fluid (ml)", 0, 10000, 2500)
        Bl_loss = st.number_input("Blood Loss (ml)", 0, 5000, 200)
        Ephedrine_mg = st.number_input("Ephedrine (mg)", 0, 100, 0)
        Levophed_mcg = st.number_input("Levophed (mcg)", 0, 1000, 0)
        Hypotension = st.selectbox("Hypotension", ["No", "Yes"])
        Alb = st.number_input("Albumin (g/dL)", 0.0, 6.0, 4.2)
        NLR1 = st.number_input("NLR1", 0.0, 30.0, 2.0)

    with c3:
        Type_Op = st.selectbox("Type of Operation", 
                               ["Wedge", "Segment", "Lobectomy", "Pneumonectomy", "Decorticate", "Other"])
        Dx = st.selectbox("Diagnosis Type", ["Benign", "Malignant", "Infection"])
        Typ_Anal = st.selectbox("Anesthesia Type", 
                                ["TEA/TVP (thoracic paravertebral nerve block)", "IV opioid"])

    submitted = st.form_submit_button("🔮 Predict AKI Risk")

# --- Prediction ---
if submitted:
    type_op_map = {
        "Wedge": 0,
        "Segment": 1,
        "Lobectomy": 2,
        "Pneumonectomy": 3,
        "Decorticate": 4,
        "Other": 5
    }

    dx_map = {
        "Benign": 0,
        "Malignant": 1,
        "Infection": 2
    }

    typ_anal_map = {
        "TEA/TVP (thoracic paravertebral nerve block)": 0,
        "IV opioid": 1
    }

    X = pd.DataFrame([{
        "Alb": Alb,
        "DM": yesno(DM),
        "Dur_sx": Dur_sx,
        "BW": BW,
        "Total_HES_ml": Total_HES_ml,
        "CVD": yesno(CVD),
        "HT": yesno(HT),
        "Age": Age,
        "CAD": yesno(CAD),
        "Levophed_mcg": Levophed_mcg,
        "Height": Height,
        "BMI_corrected": BMI_corrected,
        "ASA_recode": ASA_recode,
        "Ephedrine_mg": Ephedrine_mg,
        "Type_Op": type_op_map[Type_Op],
        "ARB": yesno(ARB),
        "Total_blood_ml": Total_blood_ml,
        "Hypotension": yesno(Hypotension),
        "Fluid_ml": Fluid_ml,
        "Dx": dx_map[Dx],
        "Typ_Anal": typ_anal_map[Typ_Anal],
        "Bl_loss": Bl_loss,
        "Emer_surg": yesno(Emer_surg),
        "Diuretics": yesno(Diuretics),
        "NLR1": NLR1
    }])

    try:
        prob = model.predict_proba(X)[0][1]
        prob_percent = prob * 100

        if prob < LOW_RISK_TH:
            risk = "Low"
        elif prob < HIGH_RISK_TH:
            risk = "Moderate"
        else:
            risk = "High"

        st.subheader("🩺 Prediction Result")

        if risk == "Low":
            st.success(f"🟢 Low Risk of AKI ({prob_percent:.2f}%)")
        elif risk == "Moderate":
            st.warning(f"🟡 Moderate Risk of AKI ({prob_percent:.2f}%)")
        else:
            st.error(f"🔴 High Risk of AKI ({prob_percent:.2f}%)")

        st.caption(f"*** Thresholds → Low<{LOW_RISK_TH*100:.0f}% | "
                   f"Moderate {LOW_RISK_TH*100:.0f}–{HIGH_RISK_TH*100:.0f}% | "
                   f"High≥{HIGH_RISK_TH*100:.0f}%")

    except Exception as e:
        st.error(f"Error during prediction: {e}")

st.write("---")
st.caption("Developed for Machine Learning Project")
