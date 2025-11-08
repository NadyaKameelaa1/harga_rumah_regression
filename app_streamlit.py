import streamlit as st
import pandas as pd
import joblib

best_model = joblib.load("bestmodelRF_harga_rumah.joblib")

st.title("🏠 Prediksi Harga Rumah")
st.write("Masukkan detail rumah di bawah untuk memprediksi harganya berdasarkan model regresi yang telah dilatih.")

luas_rumah = st.number_input("Luas Rumah (m²)", min_value=20.0, step=1.0)
jumlah_kamar = st.number_input("Jumlah Kamar", min_value=1, step=1)
usia_bangunan = st.number_input("Usia Bangunan", min_value=1, step=1)

lokasi = st.selectbox("Lokasi", ["Pusat Kota", "Pinggiran", "Desa"])
dekat_jalan_raya = st.selectbox("Dekat Jalan Raya", ["Ya", "Tidak"])

if st.button("Prediksi Harga"):
    data_baru = pd.DataFrame([[
    luas_rumah, jumlah_kamar, usia_bangunan, lokasi, dekat_jalan_raya
    ]], columns=[
    "luas_rumah", "jumlah_kamar", "usia_bangunan", "lokasi", "dekat_jalan_raya"
    ])
    prediksi = best_model.predict(data_baru)[0]
    st.success(f"🏡 Estimasi harga rumah: **Rp {prediksi:,.0f}**")
    st.balloons()


st.divider()
st.caption("Dibuat untuk latihan seleksi LKS oleh Nadya")