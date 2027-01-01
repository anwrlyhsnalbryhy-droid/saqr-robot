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
import hashlib

st.set_page_config(page_title="صقر روبوت - اليمن", page_icon="🤖")
st.title("🤖 صقر روبوت (المحادثة التلقائية)")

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

# 4. ذاكرة المحادثات الدائمة
CHAT_FILE = "chat_log.csv"

def load_chat_history():
    if os.path.exists(CHAT_FILE):
        return pd.read_csv(CHAT_FILE).to_dict("records")
    return []

def save_chat_message(role, text):
    history = load_chat_history()
    history.append({"role": role, "text": text})
    pd.DataFrame(history).to_csv(CHAT_FILE, index=False)

# 5. دالة نطق الروبوت بالصوت اليمني الرسمي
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

st.write("YOLO: ✅ | Brain: ✅ | الصوت التلقائي: ✅")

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

# قسم المحادثة الصوتية التلقائية
st.subheader("🎙️ اسولف مع صقر (تلقائي بدون زر إرسال)")
auto_mode = st.toggle("تفعيل الرد التلقائي الفوري بعد التسجيل", value=True)
voice_input = st.audio_input("اضغط على الميكروفون وتكلم بصوتك (سيرد صقر تلقائياً بعد إيقاف التسجيل):")
text_input = st.text_input("أو اكتب سالفتك هنا:")
manual_send = st.button("إرسال النص") if text_input else False

# منع تكرار إرسال نفس التسجيل الصوتي مرتين
if "last_audio_hash" not in st.session_state:
    st.session_state["last_audio_hash"] = ""

should_process = False
audio_bytes = None

if voice_input and auto_mode:
    audio_bytes = voice_input.getvalue()
    current_hash = hashlib.md5(audio_bytes).hexdigest()
    if current_hash != st.session_state["last_audio_hash"]:
        st.session_state["last_audio_hash"] = current_hash
        should_process = True
elif manual_send and text_input:
    should_process = True

if should_process:
    if not api_key and not (text_input and any(w in text_input for w in ["معلمك", "مخترعك", "برمجك", "صنعك"])):
        st.warning("⚠️ حط مفتاح Gemini API في القائمة الجانبية (السهم >> أعلى اليسار) عشان أقدر أسمعك وأرد تلقائياً.")
    else:
        decision = int(movement_brain.predict([[distance, speed]])[0])
        st.session_state["last_state"] = (distance, speed, decision)
        safety_status = "الطريق سالك وآمن للتحرك" if decision == 1 else "خطر! الطريق مسدود أو السرعة عالية، لازم أوقف"
        
        creator_reply = "مُعَلِّمِي وَمُخْتَرِعِي هُوَ المُهَنْدِسُ أَنْوَر، هُوَ اللَّي بَرْمَجَنِي وَعَلَّمَنِي كِيف أَشُوف وَأَسْمَع وَأَسُولِف مَعَ النَّاس، وَكُلَّ يَوْم يَزِيد يَدَرِّبَنِي عَشَان أَصِير أَذْكَى وَأَفْضَل!"
        
        if text_input and any(w in text_input for w in ["معلمك", "مخترعك", "برمجك", "صنعك"]):
            reply = creator_reply
            save_chat_message("أنت", text_input)
            save_chat_message("صقر", reply)
            st.success(f"🤖 صقر: {reply}")
            speak_yemeni(reply)
        else:
            with st.spinner("صقر يسمعك ويفكر..."):
                try:
                    client = genai.Client(api_key=api_key)
                    past_chats = load_chat_history()[-10:]
                    history_text = "\n".join([f"{m['role']}: {m['text']}" for m in past_chats])
                    
                    system_instruction = (
                        f"أنت روبوت ذكي ومساعد اسمك 'صقر' من اليمن (صنعاء). "
                        f"شخصيتك اجتماعية جداً، تحب الكلام والسوالف، وتشرح كل شيء بالتفصيل وبأسلوب ممتع ومفيد. "
                        f"تحدث باللهجة اليمنية البيضاء الواضحة والمحببة (استخدم كلمات مثل: أبشر، من عيوني، يا خبير، ذلحين، ماشي حالك، تمام، حاضرين، إيش تشتي، يا سلام عليك، والله شوف). "
                        f"قاعدة صارمة ومهمة جداً: لا تذكر اسم معلمك أو مخترعك نهائياً في أي محادثة عادية، ولكن فقط إذا سألك المستخدم صراحة عن معلمه أو مخترعه أو من برمجه أو من صنعه، فأجب بهذا النص بالحرف الواحد دون زيادة أو نقصان: '{creator_reply}'. "
                        f"في بقية الأسئلة العادية، اكتب ردك بشكل مفصل وطويل نوعاً ما (فقرة أو فقرتين) بدون أي رموز أو علامات نجمية، وضع التشكيل الخفيف على الكلمات اليمنية لكي ينطقها قارئ الصوت بوضوح تام. "
                        f"حالة الطريق أمامك الآن: {safety_status}. "
                        f"الأشياء التي تراها بكاميرتك الآن: {detected_items}. "
                        f"سجل المحادثات السابقة:\n{history_text}\n"
                        f"استمع لصوت المستخدم أو اقرأ رسالته، وسولف معه وجاوبه بالتفصيل باللهجة اليمنية."
                    )
                    
                    contents = [system_instruction]
                    if audio_bytes:
                        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"))
                    else:
                        contents.append(text_input)
                        
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=contents
                    )
                    reply = response.text.replace("*", "")
                    
                    user_msg = "🎙️ (رسالة صوتية)" if audio_bytes else text_input
                    save_chat_message("أنت", user_msg)
                    save_chat_message("صقر", reply)
                    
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

# عرض سجل المحادثات الدائمة
st.divider()
with st.expander("📜 سجل السوالف والمحادثات المحفوظة"):
    saved_chats = load_chat_history()
    if saved_chats:
        for chat in reversed(saved_chats):
            st.write(f"**{chat['role']}:** {chat['text']}")
        if st.button("🗑️ مسح سجل المحادثات"):
            os.remove(CHAT_FILE)
            st.rerun()
    else:
        st.caption("لا توجد محادثات محفوظة بعد.")
