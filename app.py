import streamlit as st
import pandas as pd
import joblib
import pickle

# --- 1. Loading trained LBW prediction model and required encoders
@st.cache_resource
def load_lbw_model():
    try:
        model = joblib.load('random_forest_model.pkl')
        with open('fitted_encoders.pkl', 'rb') as f:
            fitted_encoders = pickle.load(f)
        with open('feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        return model, fitted_encoders, feature_columns
    except FileNotFoundError:
        st.error("Required Model files are missing.Please check the project folder. ")
        st.stop()

model, encoders, FEATURE_COLUMNS = load_lbw_model()

# --- 2. Streamlit App Layout ---
st.set_page_config(page_title="LBW Predictor", layout="centered")
st.title("🏏 LBW Decision Prediction App")
st.subheader("Random Forest Model Deployment")
st.write("---")

with st.form(key='lbw_prediction_form'):
    st.header("Enter Ball Parameters")

    # Feature 1 (Numerical)
    speed = st.number_input(
        "Ball Speed (km/h):",
        min_value=80.0, max_value=160.0, value=111.0, step=0.1
    )

    col1, col2, col3 = st.columns(3)

    # Feature 2: pitch_zone - Options pulled directly from the loaded encoder
    pitch_zone_input = col1.selectbox("Pitch Zone:", encoders['pitch_zone'].classes_) 

    # Feature 3: impact_line
    impact_line_input = col2.selectbox("Impact Line:", encoders['impact_line'].classes_)

    # Feature 4: hit_in_line
    # NOTE: Since only 'Yes' exists in the data, the option list will be ['Yes']
    hit_in_line_input = col3.selectbox("Hitting in Line:", encoders['hit_in_line'].classes_)

    # Feature 5: bat_involved
    bat_involved_input = col1.selectbox("Bat Involved:", encoders['bat_involved'].classes_)

    # Feature 6: projected_wickets
    projected_wickets_input = col2.selectbox("Projected Wickets:", encoders['projected_wickets'].classes_)
    
    st.markdown("---")
    submitted = st.form_submit_button("Predict Decision")

# --- 3. Prediction Logic ---
if submitted:
    
    # a. Transform categorical inputs using the loaded encoders (Text -> Number)
    try:
        pitch_zone_encoded = encoders['pitch_zone'].transform([pitch_zone_input])[0]
        impact_line_encoded = encoders['impact_line'].transform([impact_line_input])[0]
        hit_in_line_encoded = encoders['hit_in_line'].transform([hit_in_line_input])[0]
        bat_involved_encoded = encoders['bat_involved'].transform([bat_involved_input])[0]
        projected_wickets_encoded = encoders['projected_wickets'].transform([projected_wickets_input])[0]
        
    except ValueError as e:
        st.error(f"Error during encoding: {e}")
        st.stop()
    
    # b. Assemble feature vector (MUST be in the correct order as defined by FEATURE_COLUMNS)
    final_input = [
        speed, 
        pitch_zone_encoded, 
        impact_line_encoded, 
        hit_in_line_encoded, 
        bat_involved_encoded, 
        projected_wickets_encoded
    ]
    
    # c. Create DataFrame for prediction
    input_df = pd.DataFrame([final_input], columns=FEATURE_COLUMNS)

    # d. Make Prediction
    prediction_raw = model.predict(input_df)[0]
    
    # e. Decode Result (1=OUT, 0=NOT OUT)
    # The saved encoder for 'decision' was ['Not Out', 'Out'], so 0='Not Out', 1='Out'.
    decision = "OUT" if prediction_raw == 1 else "NOT OUT"

    # f. Display Result
    st.write("---")
    st.markdown(f"## Umpire's Predicted Decision:")
    if decision == "OUT":
        st.error(f"🚨 **{decision}** 🚨")
        st.balloons()
    else:
        st.success(f"✅ **{decision}** ✅")
    
    with st.expander("Show Encoded Data Sent to Model"):
        st.dataframe(input_df)