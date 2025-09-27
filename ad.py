import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Student Marks Predictor", layout="centered")

st.title("🎓 Student Marks Prediction")

# -------------------------
# 1. Load dataset & train model
# -------------------------
df = pd.read_csv("Extracted_Student_Marks.csv")

# Clean "Name" column
if "Name" in df.columns:
    df["Name"] = df["Name"].apply(lambda x: str(x).replace("/", "").strip())

# Features & Target
X = df[["AI_ML_ESE", "AI_ML_ISA", "RM_ESE", "RM_ISA", "Elective_ESE", "Elective_ISA"]]
df["Overall_Total"] = df["AI_ML_Total"] + df["RM_Total"] + df["Elective_Total"]
y = df["Overall_Total"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------
# 2. Input fields
# -------------------------
st.subheader("Enter Marks to Predict Overall Total")

col1, col2 = st.columns(2)

with col1:
    AI_ML_ESE = st.number_input("AI_ML_ESE", min_value=0, max_value=100, step=1)
    RM_ESE = st.number_input("RM_ESE", min_value=0, max_value=100, step=1)
    Elective_ESE = st.number_input("Elective_ESE", min_value=0, max_value=100, step=1)

with col2:
    AI_ML_ISA = st.number_input("AI_ML_ISA", min_value=0, max_value=50, step=1)
    RM_ISA = st.number_input("RM_ISA", min_value=0, max_value=50, step=1)
    Elective_ISA = st.number_input("Elective_ISA", min_value=0, max_value=50, step=1)

# -------------------------
# 3. Predict Button
# -------------------------
if st.button("🔮 Predict Total"):
    input_data = [[AI_ML_ESE, AI_ML_ISA, RM_ESE, RM_ISA, Elective_ESE, Elective_ISA]]
    predicted_total = model.predict(input_data)[0]
    st.success(f"📊 Predicted Overall Total = **{predicted_total:.2f}**")
