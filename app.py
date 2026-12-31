
import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile

st.set_page_config(page_title="AI Detection App", layout="wide")
st.title("🧠 AI Object & Customer Detection")

# Sidebar
st.sidebar.header("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Choose Detection Type",
    ["Object Detection (COCO)", "Customer Detection (Custom)"]
)

source = st.sidebar.radio(
    "Choose Input Source",
    ["Webcam", "Upload Image", "Upload Video"]
)

# Load model
@st.cache_resource
def load_model(choice):
    if choice == "Object Detection (COCO)":
        return YOLO("yolov8n.pt")
    else:
        return YOLO("best.pt")

model = load_model(model_choice)

# ⭐ Counter display area
counter_placeholder = st.empty()

# ---------------- IMAGE ----------------
if source == "Upload Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        frame = np.array(image)

        results = model(frame)
        annotated = results[0].plot()

        # ⭐ COUNT OBJECTS
        count = len(results[0].boxes)
        counter_placeholder.metric("Detected Objects", count)

        st.image(annotated, caption="Detection Result", use_column_width=True)

# ---------------- VIDEO ----------------
elif source == "Upload Video":
    uploaded_file = st.file_uploader("Upload Video", type=["mp4","avi","mov"])

    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated = results[0].plot()

            # ⭐ COUNT OBJECTS
            count = len(results[0].boxes)
            counter_placeholder.metric("Detected Objects", count)

            stframe.image(annotated, channels="BGR")

        cap.release()

# ---------------- WEBCAM ----------------
elif source == "Webcam":
    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.write("Camera error")
            break

        results = model(frame)
        annotated = results[0].plot()

        # ⭐ COUNT OBJECTS
        count = len(results[0].boxes)
        counter_placeholder.metric("Detected Objects", count)

        FRAME_WINDOW.image(annotated, channels="BGR")

    cap.release()