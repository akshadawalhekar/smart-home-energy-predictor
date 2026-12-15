import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Smart Home Energy Predictor", page_icon="⚡", layout="centered")

st.title("⚡ Smart Home Energy Usage Predictor")
st.markdown("Predict 10-minute household appliance power consumption (**Wh**) using environmental and usage parameters.")

# Load data & train model directly on the server (cached so it runs only once)
@st.cache_resource
def load_and_train_model():
    url = "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv"
    df = pd.read_csv(url)
    df['hour'] = pd.to_datetime(df['date']).dt.hour
    features = ['hour', 'lights', 'T1', 'RH_1', 'T_out', 'RH_out']
    X = df[features]
    y = df['Appliances']
    model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42)
    model.fit(X, y)
    return model
    

with st.spinner("Initializing AI model..."):
    model = load_and_train_model()

st.subheader("1. Enter Household & Weather Conditions")
col1, col2 = st.columns(2)

with col1:
    hour = st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", 0, 23, 19)
    lights = st.slider("Lighting Energy Usage (Wh)", 0, 70, 10)
    t_in = st.slider("Indoor Room Temperature (°C)", 15.0, 30.0, 21.5)

with col2:
    rh_in = st.slider("Indoor Humidity (%)", 20.0, 65.0, 40.0)
    t_out = st.slider("Outdoor Temperature (°C)", -5.0, 35.0, 14.0)
    rh_out = st.slider("Outdoor Humidity (%)", 20.0, 100.0, 75.0)

st.divider()

if st.button("Predict Energy Consumption", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [[hour, lights, t_in, rh_in, t_out, rh_out]],
        columns=['hour', 'lights', 'T1', 'RH_1', 'T_out', 'RH_out']
    )
    prediction = model.predict(input_df)[0]

    st.metric(label="Predicted Appliance Energy Usage", value=f"{prediction:.2f} Wh")

    if prediction > 150:
        st.error("⚠️ **High Energy Spike Detected:** Heavy appliance load likely. Consider shifting high-power tasks to off-peak hours.")
    elif prediction > 80:
        st.warning("🟡 **Moderate Consumption:** Normal active household usage.")
    else:
        st.success("🟢 **Optimal / Low Usage:** Energy-efficient household state.")
