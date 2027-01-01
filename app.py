import streamlit as st
from streamlit_mic_recorder import mic_recorder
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
st.title("🤖 صقر روبوت (صوت وكتابة)")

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

# 5. توليد الصوت اليمني
async def generate_voice(text):
    communicate = edge_tts.Communicate(text, "ar-YE-SalehNeural")
    audio_fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_fp.write(chunk["data"])
    audio_fp.seek(0)
    return audio_fp

def get_audio_bytes(text):
    try:
        return asyncio.run(generate_voice(text)).getvalue()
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
            return asyncio.run(fallback_voice()).getvalue()
        except Exception as e:
            st.warning(f"تعذر توليد الصوت: {e}")
            return None

if "last_reply" not in st.session_state:
    st.session_state["last_reply"] = ""
if "last_audio" not in st.session_state:
    st.session_state["last_audio"] = None
if "last_audio_id" not in st.session_state:
    st.session_state["last_audio_id"] = None

# عرض رد صقر الأخير ومشغل الصوت في أعلى الشاشة دائماً
if st.session_state["last_reply"]:
    st.success(f"🤖 **صقر:** {st.session_state['last_reply']}")
    if st.session_state["last_audio"]:
        st.audio(st.session_state["last_audio"], format="audio/mp3", autoplay=True)

# قسم المحادثة بالصوت أو الكتابة
st.subheader("🎙️ تكلم بالصوت أو اكتب رسالة")
audio_data = mic_recorder(
    start_prompt="🎙️ اضغط هنا وتكلم بصوتك",
    stop_prompt="⏹️ اضغط هنا لإرسال كلامك لصقر",
    just_once=True,
    use_container_width=True,
    key="saqr_mic"
)

text_input = st.text_input("أو اكتب رسالتك هنا:")
send_text = st.button("إرسال الرسالة النصية 📩", use_container_width=True)

# قسم الكاميرا والحساسات
with st.expander("📷 الكاميرا وإعدادات المسافة والسرعة"):
    uploaded_file = st.file_uploader("ارفع صورة من كاميرا الروبوت:", type=["jpg", "png", "jpeg"])
    detected_items = []
    if uploaded_file:
        image = Image.open(uploaded_file)
        results = yolo_model(image)
        st.image(results[0].plot(), caption="ما يراه صقر أمامه", use_container_width=True)
        for box in results[0].boxes:
            detected_items.append(yolo_model.names[int(box.cls[0])])
    distance = st.slider("المسافة أمام الروبوت (سم):", 5, 100, 50)
    speed = st.slider("سرعة الروبوت:", 10, 100, 30)

# دالة موحدة لمعالجة الصوت أو النص
def process_interaction(is_voice=False, audio_bytes=None, user_text=""):
    creator_reply = "مُعَلِّمِي وَمُخْتَرِعِي هُوَ المُهَنْدِسُ أَنْوَر، هُوَ اللَّي بَرْمَجَنِي وَعَلَّمَنِي كِيف أَشُوف وَأَسْمَع وَأَسُولِف مَعَ النَّاس، وَكُلَّ يَوْم يَزِيد يَدَرِّبَنِي عَشَان أَصِير أَذْكَى وَأَفْضَل!"
    
    if not is_voice and any(w in user_text for w in ["معلمك", "مخترعك", "برمجك", "صنعك"]):
        save_chat_message("أنت", user_text)
        save_chat_message("صقر", creator_reply)
        st.session_state["last_reply"] = creator_reply
        st.session_state["last_audio"] = get_audio_bytes(creator_reply)
        st.rerun()
        return

    if not api_key:
        st.warning("⚠️ حط مفتاح Gemini API في القائمة الجانبية (>>) أولاً!")
        return

    with st.spinner("صقر يسمعك ويفكر..."):
        try:
            client = genai.Client(api_key=api_key)
            decision = int(movement_brain.predict([[distance, speed]])[0])
            safety_status = "الطريق سالك وآمن للتحرك" if decision == 1 else "خطر! الطريق مسدود، لازم أوقف"
            past_chats = load_chat_history()[-8:]
            history_text = "\n".join([f"{m['role']}: {m['text']}" for m in past_chats])
            
            system_instruction = (
                f"أنت روبوت ذكي ومساعد اسمك 'صقر' من اليمن (صنعاء). "
                f"تحدث باللهجة اليمنية البيضاء الواضحة والمحببة (أبشر، من عيوني، يا خبير، ذلحين، ماشي حالك). "
                f"قاعدة صارمة ومهمة جداً: لا تذكر اسم معلمك أو مخترعك نهائياً في المحادثة العادية، ولكن فقط إذا سمعت أو قرأت المستخدم يسألك 'من هو معلمك' أو 'من مخترعك' أو 'من برمجك' أو 'من صنعك'، فأجب بهذا النص بالحرف الواحد دون زيادة أو نقصان: '{creator_reply}'. "
                f"في بقية الأسئلة العادية، اجعل ردك طبيعياً ومفيداً (3 إلى 4 جمل) بدون أي رموز أو علامات نجمية، وضع التشكيل الخفيف لنطق واضح. "
                f"حالة الطريق: {safety_status}. ما تراه الكاميرا: {detected_items}.\n"
                f"سجل المحادثة:\n{history_text}\n"
                f"استمع لصوت المستخدم أو اقرأ رسالته ورد عليه مباشرة."
            )
            
            contents = [system_instruction]
            if is_voice:
                contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm"))
            else:
                contents.append(user_text)
                
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents
            )
            reply = response.text.replace("*", "")
            save_chat_message("أنت", "🎙️ (رسالة صوتية)" if is_voice else user_text)
            save_chat_message("صقر", reply)
            
            st.session_state["last_reply"] = reply
            st.session_state["last_audio"] = get_audio_bytes(reply)
            st.rerun()
            
        except Exception as e:
            st.error(f"خطأ في الاتصال: {e}")

# تشغيل المعالجة عند استلام صوت أو نص
if audio_data and audio_data["id"] != st.session_state["last_audio_id"]:
    st.session_state["last_audio_id"] = audio_data["id"]
    process_interaction(is_voice=True, audio_bytes=audio_data["bytes"])
elif send_text and text_input.strip():
    process_interaction(is_voice=False, user_text=text_input.strip())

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
