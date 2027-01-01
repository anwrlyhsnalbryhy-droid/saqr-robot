import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from ultralytics import YOLO
from sklearn.tree import DecisionTreeClassifier
from google import genai
import edge_tts
import asyncio
import pandas as pd
import os
import io
import base64

st.set_page_config(page_title="صقر روبوت - مكالمة حية", page_icon="🤖")
st.title("🤖 صقر روبوت (مكالمة صوتية حية)")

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

# 5. توليد الصوت اليمني بصيغة Base64 للتشغيل التلقائي الفوري
async def generate_voice(text):
    communicate = edge_tts.Communicate(text, "ar-YE-SalehNeural")
    audio_fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_fp.write(chunk["data"])
    audio_fp.seek(0)
    return audio_fp

def get_audio_base64(text):
    try:
        audio_bytes = asyncio.run(generate_voice(text)).getvalue()
        return base64.b64encode(audio_bytes).decode()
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
            audio_bytes = asyncio.run(fallback_voice()).getvalue()
            return base64.b64encode(audio_bytes).decode()
        except Exception:
            return ""

# استقبال الكلام القادم من الميكروفون الحي عبر رابط الصفحة
spoken_text = st.query_params.get("speech", "")

if "last_processed_speech" not in st.session_state:
    st.session_state["last_processed_speech"] = ""
if "last_reply" not in st.session_state:
    st.session_state["last_reply"] = ""
if "last_audio_b64" not in st.session_state:
    st.session_state["last_audio_b64"] = ""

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

# معالجة الكلام التلقائي بمجرد سماع أي جملة
if spoken_text and spoken_text != st.session_state["last_processed_speech"]:
    st.session_state["last_processed_speech"] = spoken_text
    
    creator_reply = "مُعَلِّمِي وَمُخْتَرِعِي هُوَ المُهَنْدِسُ أَنْوَر، هُوَ اللَّي بَرْمَجَنِي وَعَلَّمَنِي كِيف أَشُوف وَأَسْمَع وَأَسُولِف مَعَ النَّاس، وَكُلَّ يَوْم يَزِيد يَدَرِّبَنِي عَشَان أَصِير أَذْكَى وَأَفْضَل!"
    
    if any(w in spoken_text for w in ["معلمك", "مخترعك", "برمجك", "صنعك"]):
        reply = creator_reply
        save_chat_message("أنت", spoken_text)
        save_chat_message("صقر", reply)
        st.session_state["last_reply"] = reply
        st.session_state["last_audio_b64"] = get_audio_base64(reply)
    elif not api_key:
        st.warning("⚠️ حط مفتاح Gemini API في القائمة الجانبية (>>) أولاً!")
    else:
        decision = int(movement_brain.predict([[distance, speed]])[0])
        safety_status = "الطريق سالك وآمن للتحرك" if decision == 1 else "خطر! الطريق مسدود، لازم أوقف"
        try:
            client = genai.Client(api_key=api_key)
            past_chats = load_chat_history()[-8:]
            history_text = "\n".join([f"{m['role']}: {m['text']}" for m in past_chats])
            
            system_instruction = (
                f"أنت روبوت ذكي ومساعد اسمك 'صقر' من اليمن (صنعاء). "
                f"تحدث باللهجة اليمنية البيضاء الواضحة والمحببة (أبشر، من عيوني، يا خبير، ذلحين، ماشي حالك). "
                f"قاعدة صارمة: لا تذكر اسم معلمك أو مخترعك نهائياً في المحادثة العادية، وفقط إذا سُئلت من هو معلمك أو مخترعك أو من برمجك أجب بهذا النص حرفياً: '{creator_reply}'. "
                f"اجعل ردك طبيعياً ومناسباً لمكالمة صوتية (3 إلى 4 جمل مفيدة) بدون أي رموز أو علامات نجمية، وضع التشكيل الخفيف لنطق واضح. "
                f"حالة الطريق: {safety_status}. ما تراه الكاميرا: {detected_items}.\n"
                f"سجل المحادثة:\n{history_text}\n"
                f"المستخدم قال لك الآن: {spoken_text}"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=system_instruction
            )
            reply = response.text.replace("*", "")
            save_chat_message("أنت", spoken_text)
            save_chat_message("صقر", reply)
            st.session_state["last_reply"] = reply
            st.session_state["last_audio_b64"] = get_audio_base64(reply)
        except Exception as e:
            st.error(f"خطأ في الاتصال: {e}")

# عرض رد صقر الأخير
if st.session_state["last_reply"]:
    st.info(f"🗣️ **أنت:** {st.session_state['last_processed_speech']}")
    st.success(f"🤖 **صقر:** {st.session_state['last_reply']}")

# نظام الاستماع المستمر والرد الصوتي التلقائي (HTML + JavaScript)
audio_b64 = st.session_state["last_audio_b64"]

live_call_html = f"""
<div style="text-align:center; padding:15px; border-radius:15px; background:#f0f2f6; font-family:sans-serif;">
    <button id="startBtn" onclick="startLiveCall()" style="background:#ff4b4b; color:white; border:none; padding:15px 30px; font-size:18px; border-radius:30px; cursor:pointer; font-weight:bold;">
        📞 اضغط مرة واحدة لبدء المكالمة الحية المستمرة
    </button>
    <p id="statusText" style="margin-top:12px; font-size:16px; color:#333; font-weight:bold;">
        الحالة: في انتظار بدء المكالمة...
    </p>
</div>

<audio id="robotAudio" autoplay></audio>

<script>
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition;
let isCallActive = localStorage.getItem("saqr_call_active") === "true";
const audioB64 = "{audio_b64}";
const audioPlayer = document.getElementById("robotAudio");
const statusText = document.getElementById("statusText");
const startBtn = document.getElementById("startBtn");

function initRecognition() {{
    if (!SpeechRecognition) {{
        statusText.innerText = "⚠️ متصفحك لا يدعم الاستماع المستمر، استخدم Google Chrome.";
        return;
    }}
    recognition = new SpeechRecognition();
    recognition.lang = 'ar-YE';
    recognition.continuous = false;
    recognition.interimResults = false;

    recognition.onstart = function() {{
        statusText.innerText = "🎙️ صقر يسمعك الآن... تكلم بحرية!";
        statusText.style.color = "green";
    }};

    recognition.onresult = function(event) {{
        const transcript = event.results[0][0].transcript;
        statusText.innerText = "⏳ سمعتك (" + transcript + ")... جاري الرد...";
        statusText.style.color = "#d97706";
        
        const url = new URL(window.parent.location.href);
        url.searchParams.set('speech', transcript);
        window.parent.location.href = url.toString();
    }};

    recognition.onerror = function(event) {{
        if (isCallActive && event.error === 'no-speech') {{
            setTimeout(() => {{ try {{ recognition.start(); }} catch(e) {{}} }}, 300);
        }}
    }};

    recognition.onend = function() {{
        if (isCallActive && audioPlayer.paused) {{
            setTimeout(() => {{ try {{ recognition.start(); }} catch(e) {{}} }}, 400);
        }}
    }};
}}

function startLiveCall() {{
    isCallActive = true;
    localStorage.setItem("saqr_call_active", "true");
    startBtn.innerText = "🟢 المكالمة الحية شغالة (تكلم بدون لمس أي زر)";
    startBtn.style.background = "#16a34a";
    initRecognition();
    try {{ recognition.start(); }} catch(e) {{}}
}}

window.onload = function() {{
    if (isCallActive) {{
        startBtn.innerText = "🟢 المكالمة الحية شغالة (تكلم بدون لمس أي زر)";
        startBtn.style.background = "#16a34a";
        initRecognition();
        
        if (audioB64 && audioB64.length > 10) {{
            statusText.innerText = "🔊 صقر يتحدث الآن...";
            statusText.style.color = "#2563eb";
            audioPlayer.src = "data:audio/mp3;base64," + audioB64;
            audioPlayer.play().then(() => {{
                audioPlayer.onended = function() {{
                    try {{ recognition.start(); }} catch(e) {{}}
                }};
            }}).catch(() => {{
                try {{ recognition.start(); }} catch(e) {{}}
            }});
        }} else {{
            try {{ recognition.start(); }} catch(e) {{}}
        }}
    }}
}};
</script>
"""

components.html(live_call_html, height=160)
