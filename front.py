import streamlit as st
import requests

st.title("CIFAR-10 Classification")
st.write("Загрузите изображение, и модель попробует его распознать.")

uploaded_file = st.file_uploader("Сүрөт тандаңыз...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption='Жүктөлгөн сүрөт', width=300)

    if st.button("Проверка"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

        try:
            response = requests.post("http://127.0.0.1:8000/predict", files=files)

            if response.status_code == 200:
                result = response.json()
                st.success(f"Модель думает, что это: {result['Answer']}")
            else:
                st.error(f"Ката кетти: {response.status_code}")
        except Exception as e:
            st.error(f"Серверге туташуу мүмкүн эмес: {e}")

