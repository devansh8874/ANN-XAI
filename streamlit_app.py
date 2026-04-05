
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load the saved model and scaler
@st.cache_resource
def load_artifacts():
    model = load_model('ann_insurance_model.keras') # Changed to .keras
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

# Define the feature names used during training (after one-hot encoding)
X_original_columns = ['age', 'bmi', 'children', 'sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest']

st.title('Medical Charges Prediction (ANN)')
st.write('Enter the patient details to predict medical charges.')

# User inputs
age = st.slider('Age', 18, 64, 30)
sex = st.selectbox('Sex', ['female', 'male'])
bmi = st.slider('BMI', 15.0, 50.0, 25.0)
children = st.slider('Children', 0, 5, 1)
smoker = st.selectbox('Smoker', ['no', 'yes'])
region = st.selectbox('Region', ['southwest', 'southeast', 'northwest', 'northeast'])

# Create a dictionary from user inputs
input_data = {
    'age': age,
    'sex': sex,
    'bmi': bmi,
    'children': children,
    'smoker': smoker,
    'region': region
}

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# Apply one-hot encoding to match training data structure
# We need to explicitly create all dummy columns that were present during training
# and ensure the order of columns matches X_original_columns

# First, apply get_dummies to the current input
input_encoded = pd.get_dummies(input_df, columns=['sex', 'smoker', 'region'], drop_first=True)

# Reindex to ensure all X_original_columns are present and in the correct order
# Fill missing columns (e.g., if a region wasn't selected) with 0
for col in X_original_columns:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

input_final = input_encoded[X_original_columns].astype(float)

# Scale the numerical features using the pre-fitted scaler
input_scaled = scaler.transform(input_final)

# Predict button
if st.button('Predict Charges'):
    prediction = model.predict(input_scaled)
    st.success(f'Predicted Medical Charges: ${prediction[0][0]:.2f}')
