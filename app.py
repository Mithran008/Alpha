import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Erode Crop Yield Predictor", page_icon="🌾", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("erode_crop_yield_model.joblib")
    meta = joblib.load("model_metadata.joblib")
    return model, meta

model, meta = load_artifacts()

st.title("🌾 Erode District Crop Yield & Production Predictor")
st.markdown(
    f"Predict crop yield (**Tonnes/Hectare**) and total production (**Tonnes**) for **Erode District, Tamil Nadu** "
    f"using the trained **{meta['best_model_name']}** model."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    crop = st.selectbox("Select Crop", options=meta["crops"])
    year = st.number_input("Target Year", min_value=1997, max_value=2035, value=2025, step=1)
    default_area = float(meta["crop_area_medians"].get(crop, 5000.0))
    area = st.number_input("Cultivated Area (Hectares)", min_value=1.0, max_value=200000.0, value=default_area, step=50.0)

with col2:
    cal_rain = st.number_input(
        "Calendar Year Rainfall (mm, Jan–Dec)",
        min_value=50.0, max_value=2500.0,
        value=round(meta["avg_calendar_rainfall"], 2), step=10.0
    )
    agri_rain = st.number_input(
        "Agricultural Year Rainfall (mm, Jun–May)",
        min_value=50.0, max_value=2500.0,
        value=round(meta["avg_agri_rainfall"], 2), step=10.0
    )

if st.button("Predict Crop Yield & Production", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "Crop": crop,
        "Start_Year": year,
        "Area_Hectare": area,
        "Calendar_Rainfall_mm": cal_rain,
        "Agri_Rainfall_mm": agri_rain
    }])

    predicted_yield = max(0.0, float(model.predict(input_df)[0]))
    predicted_production = predicted_yield * area

    st.success("Prediction Complete!")
    m1, m2 = st.columns(2)
    m1.metric("Predicted Yield", f"{predicted_yield:.2f} Tonnes / Ha")
    m2.metric("Estimated Total Production", f"{predicted_production:,.2f} Tonnes")

with st.expander("View Model Evaluation Metrics"):
    st.dataframe(pd.DataFrame(meta["metrics"]), use_container_width=True)
