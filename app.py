import pickle
import string
import time
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(page_title="Spam Classifier", page_icon="🛡️", layout="centered")

ps = PorterStemmer()


@st.cache_resource
def load_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    stopwords.ensure_loaded()
    return set(stopwords.words("english"))


STOP_WORDS = load_nltk()


def transform_text(text: str) -> str:
    tokens = [t for t in nltk.word_tokenize(text.lower()) if t.isalnum()]
    stemmed = [ps.stem(t) for t in tokens if t not in STOP_WORDS and t not in string.punctuation]
    return " ".join(stemmed)


@st.cache_resource
def load_artifacts():
    base_dir = Path(__file__).resolve().parent
    with open(base_dir / "vectorizer.pkl", "rb") as f_vec, open(base_dir / "model.pkl", "rb") as f_mod:
        return pickle.load(f_vec), pickle.load(f_mod)


tfidf, model = load_artifacts()

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(ellipse at 12% 8%, #fce7f3 0, transparent 34%),
                radial-gradient(ellipse at 88% 18%, #dbeafe 0, transparent 32%),
                linear-gradient(145deg, #f8f7ff, #effaff);
            color: #25304a;
        }
        [data-testid="stHeader"] {background: transparent;}
        .block-container {max-width: 800px; padding-top: 2.5rem;}
        .title {
            background: linear-gradient(90deg, #7c3aed, #db2777, #0891b2);
            background-clip: text;
            -webkit-background-clip: text;
            color: transparent;
            text-align: center;
            font-size: 2.6rem;
            font-weight: 800;
            margin-bottom: .35rem;
        }
        .subtitle {text-align:center; color:#64748b; margin-bottom:1.5rem;}
        .stTextArea textarea {
            background: rgba(255,255,255,.9);
            color: #25304a;
            border: 2px solid #c4b5fd;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(109,40,217,.08);
        }
        .stTextArea textarea:focus {
            border-color: #06b6d4;
            box-shadow: 0 0 0 3px rgba(6,182,212,.18);
        }
        .stButton > button {
            border: 0;
            border-radius: 12px;
            color: white;
            background: linear-gradient(110deg, #0891b2, #2563eb);
            font-weight: 700;
            box-shadow: 0 6px 16px rgba(8,145,178,.2);
            transition: transform .15s ease, box-shadow .15s ease;
        }
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(110deg, #7c3aed, #db2777);
            box-shadow: 0 6px 16px rgba(124,58,237,.22);
        }
        .stButton > button:hover {
            color: white;
            transform: translateY(-2px);
            box-shadow: 0 9px 20px rgba(124,58,237,.3);
            border: 0;
        }
        div[data-testid="stAlert"] {
            background: #fff7ed;
            border: 1px solid #fdba74;
            border-radius: 14px;
            color: #9a3412;
        }
        .box {
            padding: 1.25rem;
            border-radius: 18px;
            text-align: center;
            color: #fff;
            margin-top: 1rem;
            box-shadow: 0 10px 24px rgba(37,48,74,.16);
        }
        .spam {background: linear-gradient(135deg, #fb7185, #e11d48);}
        .ham {background: linear-gradient(135deg, #34d399, #059669);}
    </style>
    <div class="title">🛡️ Email/SMS Spam Classifier</div>
    <div class="subtitle">A little clarity for every message.</div>
    """,
    unsafe_allow_html=True,
)

input_sms = st.text_area(
    "Message",
    key="sms",
    height=150,
    placeholder="Type your email or SMS message here...",
    label_visibility="collapsed",
)


def clear_text():
    st.session_state.sms = ""


col1, col2 = st.columns(2)
predict = col1.button("🔍 Predict", use_container_width=True, type="primary")
col2.button("🔄 Clear", use_container_width=True, on_click=clear_text)

if predict:
    if not input_sms.strip():
        st.warning("⚠️ Please enter a message to analyze!")
    else:
        with st.spinner("Analyzing your message..."):
            time.sleep(0.5)
            transformed_text = transform_text(input_sms)
            features = tfidf.transform([transformed_text])

        if features.nnz == 0:
            st.warning("⚠️ I couldn't recognize any words in this message. Try adding more message text.")
        else:
            pred = model.predict(features)[0]
            if pred == 1:
                st.markdown('<div class="box spam"><h3>⚠️ SPAM DETECTED</h3><p>Be cautious with this message.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="box ham"><h3>✅ NOT SPAM</h3><p>This message looks legitimate.</p></div>', unsafe_allow_html=True)