import requests
import streamlit as st

st.set_page_config(page_title="LensMind Demo", page_icon="👓")
st.title("👓 LensMind — Smart Glasses Vision")

prompt = st.text_input(
    "Instruction to glasses:",
    value="You are an AI assistant inside smart glasses. Describe what is in front of the wearer or read any text clearly in 1-2 short sentences."
)

tab1, tab2 = st.tabs(["📸 Webcam", "📁 Upload Image"])
image_file = None

with tab1:
    cam_img = st.camera_input("Tap to capture (simulates smart glasses)")
    if cam_img:
        image_file = cam_img

with tab2:
    up_img = st.file_uploader("Upload a test photo", type=["jpg", "jpeg", "png"])
    if up_img:
        image_file = up_img

if image_file and st.button("Analyze Frame"):
    with st.spinner("Sending to Gemini..."):
        res = requests.post(
            "http://localhost:8000/analyze",
            files={"file": (image_file.name, image_file.getvalue(), "image/jpeg")},
            params={"prompt": prompt},
        )
        if res.ok:
            st.success(res.json()["output"])
        else:
            st.error(f"API Error: {res.text}")
