import requests
import streamlit as st

st.set_page_config(page_title="LensMind Agent", page_icon="👓", layout="centered")
st.title("👓 LensMind — Smart Glasses AI Agent")
st.caption("Restricted Vision Agent • RAG Eyewear Context • Structured JSON • Fallback Mode")

if "history" not in st.session_state:
    st.session_state.history = []

prompt = st.text_input(
    "Instruction to glasses:",
    value="Describe what is in front of the wearer or read any text clearly."
)

# Radio selector prevents the webcam from opening when you are on Upload mode
mode = st.radio("Input Source:", ["📁 Upload Image (Camera OFF)", "📸 Live Webcam"], horizontal=True)
image_file = None

if mode == "📸 Live Webcam":
    cam_on = st.toggle("Enable Webcam", value=False)
    if cam_on:
        image_file = st.camera_input("Tap to capture a frame (turn toggle OFF to close camera)")
    else:
        st.info("Camera is currently **OFF** to save battery and privacy. Flip the toggle above when ready.")
else:
    image_file = st.file_uploader("Upload a test photo (JPG/PNG)", type=["jpg", "jpeg", "png"])

if image_file and st.button("Analyze Frame", type="primary"):
    with st.spinner("Running Agent + RAG + Vision..."):
        res = requests.post(
            "http://localhost:8000/analyze",
            files={"file": (image_file.name, image_file.getvalue(), "image/jpeg")},
            params={"prompt": prompt},
            timeout=30,
        )
        if res.ok:
            payload = res.json()
            data = payload["data"]

            col1, col2, col3 = st.columns(3)
            col1.metric("Status", payload["status"].upper())
            col2.metric("Latency", f"{payload['latency_ms']} ms")
            col3.metric("Confidence", f"{int(data.get('confidence', 0) * 100)}%")

            if data.get("category") == "out_of_scope":
                st.warning(f"🛡️ **Guardrail Triggered:** {data.get('summary')}")
            else:
                st.success(f"🔊 **Glasses Audio Output:** {data.get('summary')}")

            st.info(f"🛍️ **RAG Recommendation:** {data.get('rag_recommendation')}")

            with st.expander("View Raw Structured JSON & Detected Items"):
                st.json(payload)

            st.session_state.history.insert(0, {"prompt": prompt, "summary": data.get("summary"), "latency": payload["latency_ms"]})
        else:
            st.error(f"API Error: {res.text}")

if st.session_state.history:
    st.divider()
    st.subheader("Recent Captures")
    for item in st.session_state.history[:3]:
        st.caption(f"⏱ {item['latency']} ms — **{item['summary']}**")
