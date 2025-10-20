import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_klasifikasi_lemon.joblib")

st.set_page_config(
	page_title="Klasifikasi Lemon",
	page_icon=":lemon:"
)

st.title(":lemon: Klasifikasi Lemon")
st.markdown("Aplikasi machine learning untuk klasifikasi grade Lemon")

diameter = st.slider("Diameter", 40.0, 75.0, 51.0)
berat = st.slider("Berat", 68.0, 150.0, 90.0)
tebal_kulit = st.slider("Tebal Kulit", 3.0, 7.0, 5.0)
kadar_gula = st.slider("Kadar Gula", 6.0, 9.0, 7.0)
asal_daerah = st.pills("Asal Daerah", ["Medan", "Malang", "California"], default="Malang")
warna = st.pills("Warna", ["Hijau pekat", "Kuning kehijauan", "Kuning cerah"], default="Hijau pekat")
musim_panen = st.pills("Musim Panen", ["Awal","Puncak","Akhir"], default="Puncak")

if st.button("Prediksi", type="primary"):
	data = pd.DataFrame([[diameter,	berat, tebal_kulit, kadar_gula,	asal_daerah, musim_panen, warna]], columns=["diameter",	"berat",	"tebal_kulit",	"kadar_gula",	"asal_daerah",	"musim_panen",	"warna"])
	prediksi = model.predict(data)[0]
	presentase = max(model.predict_proba(data)[0])
	st.success(f"Prediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()

st.divider()

st.caption("Dibuat dengan :lemon: oleh **Zian khairi **")
