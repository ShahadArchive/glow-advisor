"""
Glow Advisor — Streamlit chat interface.
Run:  streamlit run app.py
"""
import json
import os
from pathlib import Path

import streamlit as st

from agent import DEFAULT_MODEL, BeautyAgent, friendly_error, user_message
from tools import load_products

st.set_page_config(page_title="Glow Advisor | مستشارة الجمال", page_icon="💄", layout="centered")

# Right-to-left layout for Arabic
st.markdown("""
<style>
  .stChatMessage, .stMarkdown, .stCaption { direction: rtl; text-align: right; }
  code, pre { direction: ltr; text-align: left; }
</style>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "data" / "products.csv"
EXAMPLES = [
    "بشرتي جافة، أبي مرطب أقل من ١٥٠ ريال",
    "أفضل واقي شمس للبشرة الدهنية؟",
    "قارني لي بين أفضل ٣ سيرومات فيها نياسيناميد",
    "هل المنتجات الأغلى في فئة الفاونديشن تقييمها أعلى؟",
]


def get_server_key():
    """Key from an environment variable (local .env / setx) or Streamlit Cloud secrets."""
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:  # no secrets file locally
            key = ""
    return key


@st.cache_data
def get_data(file_bytes=None):
    if file_bytes is not None:
        import io
        return load_products(io.BytesIO(file_bytes))
    return load_products(DATA_PATH)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ الإعدادات")
    # The owner's key stays on the server: it is never sent to the page,
    # so visitors of the public app can't read it from the password box.
    server_key = get_server_key()
    if server_key:
        st.caption("✅ مفتاح Gemini مضبوط من الخادم")
        own_key = st.text_input("مفتاحك الخاص (اختياري)", type="password")
    else:
        own_key = st.text_input("Gemini API key (مجاني)", type="password",
                                help="من aistudio.google.com/apikey — لا تشاركين المفتاح مع أحد")
    api_key = own_key or server_key
    model = st.text_input("Model", value=DEFAULT_MODEL)
    uploaded = st.file_uploader("ملف بيانات (اختياري)", type="csv",
                                help="مثلاً product_info.csv من بيانات Sephora على Kaggle")
    try:
        df = get_data(uploaded.getvalue() if uploaded else None)
    except ValueError as err:
        st.error(f"الملف غير مناسب: {err}")
        st.stop()

    st.divider()
    st.subheader("📊 نظرة على البيانات")
    c1, c2 = st.columns(2)
    c1.metric("المنتجات", f"{len(df):,}")
    c2.metric("الماركات", df["brand_name"].nunique())
    c1.metric("متوسط التقييم", f"{df['rating'].mean():.2f}")
    c2.metric("متوسط السعر", f"{df['price_sar'].median():.0f} ر.س")
    st.bar_chart(df["tertiary_category"].value_counts().head(8), horizontal=True)

    if st.button("🗑️ محادثة جديدة", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# ---------------------------------------------------------------- state
st.session_state.setdefault("api_messages", [])   # what Gemini sees
st.session_state.setdefault("chat", [])           # what the user sees

st.title("💄 Glow Advisor")
st.caption("وكيل ذكي يبحث في بيانات منتجات المكياج والعناية ويقترح لك الأنسب")

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            with st.expander(f"🔧 خطوات الوكيل ({len(msg['trace'])})"):
                for i, step in enumerate(msg["trace"], 1):
                    st.markdown(f"**{i}. `{step['tool']}`**")
                    st.code(json.dumps(step["input"], ensure_ascii=False, indent=2), language="json")
                    with st.popover("النتيجة"):
                        st.json(step["output"])

# ---------------------------------------------------------------- input
prompt = st.chat_input("اسألي عن أي منتج…")
if not st.session_state.chat:
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, use_container_width=True):
            prompt = example

if prompt:
    if not api_key:
        st.warning("حطي مفتاح Gemini في الشريط الجانبي أول.")
        st.stop()

    st.session_state.chat.append({"role": "user", "content": prompt})
    st.session_state.api_messages.append(user_message(prompt))

    with st.spinner("الوكيل يبحث ويحلل…"):
        try:
            agent = BeautyAgent(df, api_key=api_key, model=model)
            answer, messages, trace = agent.run(st.session_state.api_messages)
            st.session_state.api_messages = messages
        except Exception as err:  # noqa: BLE001
            st.session_state.api_messages.pop()   # drop the unanswered question
            answer, trace = friendly_error(err), []

    st.session_state.chat.append({"role": "assistant", "content": answer, "trace": trace})
    st.rerun()
