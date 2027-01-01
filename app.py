import streamlit as st
from PIL import Image
from ultralytics import YOLO
from sklearn.tree import DecisionTreeClassifier
from google import genai
from google.genai import types
import edge_tts
import asyncio
import pandas as pd
import os
import io

st.set_page_config(page_title="صقر روبوت - اليمن", page_icon="🤖")
st.title("🤖 صقر روبوت (سوالف باللهجة اليمنية)")

# 1. مفتاح Gemini API
api_key = st.sidebar.text_input("أدخل مفتاح Gemini API:", type="password")

# 2. تحميل نموذج الرؤية YOLO
@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")

yolo_model = load_yolo()

# 3. نظام التعلم المستمر لحركة الروبوت
MEMORY_FILE = "robot_memory.csv"

def load_and_train_brain():
    if os.path.exists(MEMORY_FILE):
        df = pd.read_csv(MEMORY_FILE)
    else:
        df = pd.DataFrame({
            "distance": list((5, 15, 50, 80)),
            "speed": list((80, 60, 20, 40)),
            "decision": list((0, 0, 1, 1))
        })
        df.to_csv(MEMORY_FILE, index=False)
    brain = DecisionTreeClassifier()
    brain.fit(df[["distance", "speed"]], df["decision"])
    return brain, df

movement_brain, memory_df = load_and_train_brain()

# 4. دالة نطق الروبوت بالصوت اليمني الرسمي
async def generate_voice(text):
    communicate = edge_tts.Communicate(text, "ar-YE-SalehNeural")
    audio_fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_fp.write(chunk["data"])
    audio_fp.seek(0)
    return audio_fp

def speak_yemeni(text):
    try:
        audio_fp = asyncio.run(generate_voice(text))
        st.audio(audio_fp, format="audio/mp3", autoplay=True)
    except Exception:
        try:
            async def fallback_voice():
                comm = edge_tts.Communicate(text, "ar-SA-HamedNeural")
                fp = io.BytesIO()
                async for ch in comm.stream():
                    if ch["type"] == "audio":
                        fp.write(ch["data"])
                fp.seek(0)
                return fp
            st.audio(asyncio.run(fallback_voice()), format="audio/mp3", autoplay=True)
        except Exception as e:
            st.warning(f"تعذر تشغيل الصوت: {e}")

# 5. ذاكرة المحادثة الطويلة
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

st.write("YOLO: ✅ | Brain: ✅ | الصوت اليمني: ✅")

# قسم الكاميرا
uploaded_file = st.file_uploader("ارفع صورة من كاميرا الروبوت (اختياري):", type=["jpg", "png", "jpeg"])
detected_items = []

if uploaded_file:
    image = Image.open(uploaded_file)
    results = yolo_model(image)
    st.image(results[0].plot(), caption="ما يراه صقر أمامه", use_container_width=True)
    for box in results[0].boxes:
        detected_items.append(yolo_model.names[int(box.cls[0])])

# قسم الحساسات
with st.expander("📡 إعدادات المسافة والسرعة"):
    distance = st.slider("المسافة أمام الروبوت (سم):", 5, 100, 50)
    speed = st.slider("سرعة الروبوت:", 10, 100, 30)

# قسم المحادثة الصوتية
st.subheader("🎙️ اسولف مع صقر روبوت")
voice_input = st.audio_input("اضغط على الميكروفون وتكلم بصوتك:")
text_input = st.text_input("أو اكتب سالفتك أو سؤالك هنا:")

if st.button("إرسال / رد يا صقر"):
    if not api_key:
        st.warning("⚠️ حط مفتاح Gemini API في القائمة الجانبية (السهم > أعلى اليسار) عشان أقدر أسمعك وأسولف معك.")
    elif not voice_input and not text_input:
        st.warning("سجّل صوتك أو اكتب شي أولاً يا خبير.")
    else:
        decision = int(movement_brain.predict([[distance, speed]])[0])
        st.session_state["last_state"] = (distance, speed, decision)
        safety_status = "الطريق سالك وآمن للتحرك" if decision == 1 else "خطر! الطريق مسدود أو السرعة عالية، لازم أوقف"
        
        try:
            client = genai.Client(api_key=api_key)
            history_text = "\n".join(st.session_state["chat_history"][-10:])
            system_instruction = (
                f"أنت روبوت ذكي ومساعد اسمك 'صقر' من اليمن (صنعاء). "
                f"شخصيتك اجتماعية جداً، تحب الكلام والسوالف، وتشرح كل شيء بالتفصيل وبأسلوب ممتع ومفيد. "
                f"تحدث باللهجة اليمنية البيضاء الواضحة والمحببة (استخدم كلمات مثل: أبشر، من عيوني، يا خبير، ذلحين، ماشي حالك، تمام، حاضرين، إيش تشتي، يا سلام عليك، والله شوف). "
                f"مهم جداً: اكتب ردك بشكل مفصل وطويل نوعاً ما (فقرة أو فقرتين) بدون أي رموز أو علامات نجمية، وضع التشكيل الخفيف على الكلمات اليمنية لكي ينطقها قارئ الصوت بوضوح تام وبدون أخطاء. "
                f"حالة الطريق أمامك الآن: {safety_status}. "
                f"الأشياء التي تراها بكاميرتك الآن: {detected_items}. "
                f"سجل المحادثة السابقة:\n{history_text}\n"
                f"استمع لصوت المستخدم أو اقرأ رسالته، وسولف معه وجاوبه بالتفصيل باللهجة اليمنية."
            )
            
            contents = [system_instruction]
            if voice_input:
                audio_bytes = voice_input.read()
                contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"))
            else:
                contents.append(text_input)
                
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents
            )
            reply = response.text.replace("*", "")
            
            user_msg = "(رسالة صوتية)" if voice_input else text_input
            st.session_state["chat_history"].append(f"المستخدم: {user_msg}")
            st.session_state["chat_history"].append(f"صقر: {reply}")
            
            st.success(f"🤖 صقر: {reply}")
            speak_yemeni(reply)
            
        except Exception as e:
            st.error(f"حصلت مشكلة في الاتصال: {e}")

# زر تصحيح قرار الحركة (التعلم المستمر)
if "last_state" in st.session_state:
    dist, spd, last_dec = st.session_state["last_state"]
    if st.button("❌ القرار كان غلط (علم صقر العكس)"):
        correct_dec = 1 if last_dec == 0 else 0
        new_row = pd.DataFrame({"distance": [dist], "speed": [spd], "decision": [correct_dec]})
        updated_df = pd.concat([memory_df, new_row], ignore_index=True)
        updated_df.to_csv(MEMORY_FILE, index=False)
        st.success("✅ تمام يا خبير، حفظت المعلومة الجديدة وبنتبه المرة الجاية!")
        st.rerun()
