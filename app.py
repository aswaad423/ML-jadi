import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. LOAD MODEL & ASSETS
@st.cache_resource
def load_assets():
    model = joblib.load('best_rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('model_features.pkl')
    return model, scaler, features

model, scaler, model_features = load_assets()

# 2. INTERFACE APP
st.set_page_config(page_title="Prediksi Kelulusan", layout="centered")
st.title("🎓 Sistem Prediksi Kelulusan Mahasiswa")
st.write("Isi formulir di bawah ini untuk melihat status kelulusan.")

# Form Input
with st.container():
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Jenis Kelamin", ["Pria", "Wanita"])
        age = st.number_input("Usia Saat Masuk", 15, 50, 19)
        scholarship = st.selectbox("Penerima Beasiswa?", ["Ya", "Tidak"])
        debtor = st.selectbox("Ada Tunggakan UKT?", ["Ya", "Tidak"])

    with col2:
        tuition = st.selectbox("Matkul Lulus Sem 1", ["> 7", "5–7", "0–5", "0"])
        tuition2 = st.selectbox("Matkul Lulus Sem 2", ["> 7", "5–7", "0–5", "0"])
        gpa1 = st.selectbox("IPK Semester 1", ["> 3.50", "2.76 – 3.50", "2.00 – 2.75", "< 2.00"])
        gpa2 = st.selectbox("IPK Semester 2", ["> 3.50", "2.76 – 3.50", "2.00 – 2.75", "< 2.00"])

# 3. PROSES DATA & PREDIKSI
if st.button("Cek Status Kelulusan", use_container_width=True):
    # Mapping input ke format model
    data = {
        'Gender': 1 if gender == "Pria" else 0,
        'Age at enrollment': age,
        'Scholarship holder': 1 if scholarship == "Ya" else 0,
        'Debtor': 1 if debtor == "Ya" else 0,
    }
    
    # Mapping Skala Nilai & Jumlah Matkul
    nilai_map = {'> 3.50': 17, '2.76 – 3.50': 14, '2.00 – 2.75': 11, '< 2.00': 5}
    qty_map = {'> 7': 12, '5–7': 6, '0–5': 3, '0': 0}
    
    data['Curricular units 1st sem (grade)'] = nilai_map[gpa1]
    data['Curricular units 2nd sem (grade)'] = nilai_map[gpa2]
    data['Curricular units 1st sem (approved)'] = qty_map[tuition]
    data['Curricular units 2nd sem (approved)'] = qty_map[tuition2]

    # Convert ke DataFrame dan samakan fiturnya
    df = pd.DataFrame([data])
    for col in model_features:
        if col not in df.columns:
            df[col] = 0
            
    # Eksekusi Prediksi
    input_scaled = scaler.transform(df[model_features])
    prediction = model.predict(input_scaled)

    # 4. TAMPILKAN HASIL
    st.divider()
    if prediction[0] == 1:
        st.success("### HASIL: GRADUATE (Lulus Tepat Waktu)")
        st.balloons()
    else:
        st.error("### HASIL: DROPOUT (Berisiko Putus Kuliah)")