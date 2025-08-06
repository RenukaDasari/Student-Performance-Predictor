import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score

# Title
st.title("🎓 Student Performance Predictor & Placement Eligibility")

# Load the dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Student_Performance.csv")
    lb = LabelEncoder()
    df['Extracurricular Activities'] = lb.fit_transform(df['Extracurricular Activities'])
    return df, lb

df, lb = load_data()

# Display Data
if st.checkbox("Show Raw Dataset"):
    st.write(df)

# Prepare data for model
x = df.drop('Performance Index', axis=1)
y = df['Performance Index']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Train model
regression = LinearRegression()
regression.fit(x_train, y_train)

# Evaluation
y_predict = regression.predict(x_test)
r2 = r2_score(y_test, y_predict)
rmse = np.sqrt(mean_squared_error(y_test, y_predict))

# Show model metrics
st.subheader("📊 Model Evaluation Metrics")
st.write(f"**R² Score**: {r2:.2f}")
st.write(f"**Root Mean Squared Error**: {rmse:.2f}")

# Input form
st.subheader("📥 Enter Student Details")

cgpa = st.slider("CGPA (0 - 10)", 0.0, 10.0, 7.0)
iq = st.slider("IQ Level (50 - 150)", 50, 150, 99)
eac = st.selectbox("Extracurricular Activities", ['Yes', 'No'])
hours = st.slider("Hours of Study", 0, 12, 9)
internship = st.selectbox("Number of Internships", [0, 1, 2, 3])

# Encode categorical input
eac_encoded = lb.transform([eac])[0]

# Prediction
if st.button("Predict Performance Index"):
    input_data = np.array([[cgpa, iq, eac_encoded, hours, internship]])
    prediction = regression.predict(input_data)[0]
    st.write(f"### 🎯 Predicted Performance Index: `{prediction:.2f}`")

    if prediction >= 60:
        st.success("✅ You are eligible for placement!")
    else:
        st.error("❌ Sorry, you are not eligible for placement.")
