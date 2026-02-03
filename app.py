import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="Cancer Prediction (KNN)", layout="centered")

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🧬 Breast Cancer Prediction using KNN")
st.write("Enter patient measurements to predict if the tumor is **Benign or Malignant**.")

# Load dataset to get feature names
df = pd.read_csv("cancer_data.csv")
if 'id' in df.columns:
    df = df.drop(columns=['id'])
if 'diagnosis' in df.columns:
    feature_cols = df.drop(columns=['diagnosis']).columns
else:
    st.error("Dataset must contain 'diagnosis' column")
    st.stop()

user_input = []

st.subheader("🔢 Input Features")

for col in feature_cols:
    val = st.number_input(f"{col}", value=float(df[col].mean()))
    user_input.append(val)

if st.button("Predict"):
    input_df = pd.DataFrame([user_input], columns=feature_cols)
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0].max()

    if pred == 1:
        st.error(f"🔴 Prediction: Malignant (Cancer) \n\nConfidence: {prob:.2f}")
    else:
        st.success(f"🟢 Prediction: Benign (Not Cancer) \n\nConfidence: {prob:.2f}")