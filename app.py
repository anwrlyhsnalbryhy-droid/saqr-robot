import os, joblib, gradio as gr, speech_recognition as sr
from gtts import gTTS
from ultralytics import YOLO

brain = joblib.load("robot_brain.pkl")
yolo = YOLO("yolov8n.pt")
tr = {"cup": "كوب", "cat": "قطة", "person": "شخص", "dining table": "طاولة", "bottle": "قارورة"}
arabic_replies = ["اتجه لليمين لتفادي العائق", "اتجه لليسار لتفادي العائق", "توقف فوراً! حماية للنظام والبطارية", "أتحرك بوضع التوفير الاقتصادي", "الطريق آمن، انطلق بأقصى سرعة"]

def saqr_robot(audio_path, img_path, left_cm, right_cm, battery):
    decision = arabic_replies[brain.predict([[left_cm, right_cm, battery]])[0]]
    cmd = ""
    if audio_path:
        r = sr.Recognizer()
        with sr.AudioFile(audio_path) as src:
            try: cmd = r.recognize_google(r.record(src), language="ar-SA")
            except: return "ما سمعتك زين، عيد كلامك لو سمحت", None

    if cmd and "صقر" not in cmd:
        reply = "نادي عليا باسمي صقر عشان أرد عليك"
    elif "توقف" in cmd or "وقف" in cmd:
        reply = "حاضر، سأتوقف فوراً في مكاني"
    elif "بطارية" in cmd or "شحن" in cmd:
        reply = f"نسبة البطارية الآن {battery} بالمئة، والوضع ممتاز"
    elif img_path:
        objs = [tr.get(yolo.names[int(c)], yolo.names[int(c)]) for c in yolo(img_path)[0].boxes.cls]
        reply = f"حياك الله، أنا صقر وشايف قدام الكاميرا: {' و '.join(set(objs))}. وقراري: {decision}" if objs else f"حياك الله، أنا صقر. قراري الحالي: {decision}"
    else:
        reply = f"حياك الله، أنا صقر. قراري الحالي: {decision}"

    gTTS(text=reply, lang="ar").save("out.mp3")
    return reply, "out.mp3"

gr.Interface(
    fn=saqr_robot,
    inputs=[
        gr.Audio(sources=["microphone"], type="filepath", label="تكلم مع صقر"),
        gr.Image(sources=["webcam"], type="filepath", label="كاميرا صقر"),
        gr.Slider(0, 200, value=85, label="المسافة يسار (سم)"),
        gr.Slider(0, 200, value=85, label="المسافة يمين (سم)"),
        gr.Slider(0, 100, value=80, label="نسبة البطارية %")
    ],
    outputs=[gr.Textbox(label="رد وقرار صقر"), gr.Audio(autoplay=True, label="الصوت")],
    title="عقل الروبوت الذكي - صقر"
).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
