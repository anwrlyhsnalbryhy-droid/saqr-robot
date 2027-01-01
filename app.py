import streamlit as st
from PIL import Image
import pickle, os

st.title("🤖 صقر روبوت (Saqr Robot)")

st.write("YOLO:", "✅" if os.path.exists("yolov8n.pt") else "❌", "| Brain:", "✅" if os.path.exists("robot_brain.pkl") else "❌")

img_file = st.file_uploader("ارفع صورة للتحليل", type=["jpg", "png", "jpeg"])
if img_file:
    img = Image.open(img_file)
    st.image(img, use_container_width=True)
    if st.button("تحليل الصورة"):
        from ultralytics import YOLO
        res = YOLO("yolov8n.pt")(img)
        st.image(res[0].plot(), use_container_width=True)

txt = st.text_input("أدخل أمراً للروبوت:")
if st.button("إرسال") and txt:
    brain = None
    for loader in ["joblib", "pickle", "torch"]:
        try:
            if loader == "joblib":
                import joblib
                brain = joblib.load("robot_brain.pkl")
            elif loader == "pickle":
                with open("robot_brain.pkl", "rb") as f:
                    brain = pickle.load(f)
            elif loader == "torch":
                import torch
                brain = torch.load("robot_brain.pkl", map_location="cpu", weights_only=False)
            break
        except Exception:
            continue
    if brain is not None:
        st.success(f"تم تحميل الدماغ بنجاح ({type(brain).__name__}) | الأمر: {txt}")
    else:
        st.warning(f"تعذر فك تشفير ملف الدماغ تلقائياً، لكن الأمر وصل: {txt}")
