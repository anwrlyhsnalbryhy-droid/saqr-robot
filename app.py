import streamlit as st, joblib, speech_recognition as sr
from gtts import gTTS
from ultralytics import YOLO

st.set_page_config(page_title="عقل الروبوت الذكي - صقر")
st.title("🤖 عقل الروبوت الذكي - صقر")

@st.cache_resource
def load_models():
    return joblib.load("robot_brain.pkl"), YOLO("yolov8n.pt")

brain, yolo = load_models()
tr = {"cup": "كوب", "cat": "قطة", "person": "شخص", "dining table": "طاولة", "bottle": "قارورة"}
replies = ["اتجه لليمين لتفادي العائق", "اتجه لليسار لتفادي العائق", "توقف فوراً! حماية للنظام والبطارية", "أتحرك بوضع التوفير الاقتصادي", "الطريق آمن، انطلق بأقصى سرعة"]

left_cm = st.slider("المسافة يسار (سم)", 0, 200, 85)
right_cm = st.slider("المسافة يمين (سم)", 0, 200, 85)
battery = st.slider("نسبة البطارية %", 0, 100, 80)

audio = st.audio_input("🎤 تكلم مع صقر")
img = st.camera_input("📷 كاميرا صقر")

if st.button("تشغيل واستجابة صقر", type="primary"):
    decision = replies[brain.predict([[left_cm, right_cm, battery]])[0]]
    cmd = ""
    if audio:
        r = sr.Recognizer()
        with sr.AudioFile(audio) as src:
            try: cmd = r.recognize_google(r.record(src), language="ar-SA")
            except: st.warning("ما سمعتك زين، عيد كلامك لو سمحت"); st.stop()

    if cmd and "صقر" not in cmd:
        reply = "نادي عليا باسمي صقر عشان أرد عليك"
    elif "توقف" in cmd or "وقف" in cmd:
        reply = "حاضر، سأتوقف فوراً في مكاني"
    elif "بطارية" in cmd or "شحن" in cmd:
        reply = f"نسبة البطارية الآن {battery} بالمئة، والوضع ممتاز"
    elif img:
        with open("temp.jpg", "wb") as f: f.write(img.getbuffer())
        objs = [tr.get(yolo.names[int(c)], yolo.names[int(c)]) for c in yolo("temp.jpg")[0].boxes.cls]
        reply = f"حياك الله، أنا صقر وشايف قدام الكاميرا: {' و '.join(set(objs))}. وقراري: {decision}" if objs else f"حياك الله، أنا صقر. قراري الحالي: {decision}"
    else:
        reply = f"حياك الله، أنا صقر. قراري الحالي: {decision}"

    st.success(reply)
    gTTS(text=reply, lang="ar").save("out.mp3")
    st.audio("out.mp3", autoplay=True)

