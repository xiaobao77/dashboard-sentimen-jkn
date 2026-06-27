import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import string
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="JKN Mobile — Analisis Sentimen",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  GLOBAL STYLES  (tema hijau-biru BPJS)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: radial-gradient(ellipse at 20% 20%, #002b1a 0%, #001a10 40%, #001020 70%, #000d1a 100%);
    background-attachment: fixed;
    color: #e0f0ea;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #00200f 0%, #001508 50%, #000d1a 100%) !important;
    border-right: 1px solid #00c85344;
}

[data-testid="stSidebar"] .stRadio label { color: #7aab90 !important; font-size: 0.88rem; }
[data-testid="stSidebar"] .stRadio label:hover { color: #00e587 !important; }

.metric-card {
    background: linear-gradient(135deg, #002b1a88 0%, #00102066 100%);
    border: 1px solid #00c85333;
    border-radius: 14px;
    padding: 20px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s;
    backdrop-filter: blur(10px);
}
.metric-card:hover { transform: translateY(-3px); border-color: #00e58755; }
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent, #00e587);
    border-radius: 14px 14px 0 0;
}
.metric-icon { font-size: 1.8rem; margin-bottom: 8px; }
.metric-value { font-size: 2rem; font-weight: 700; color: var(--accent, #00e587); line-height: 1; margin-bottom: 4px; }
.metric-label { font-size: 0.75rem; font-weight: 500; color: #3d7a5e; text-transform: uppercase; letter-spacing: 0.08em; }

.section-title {
    font-size: 1.35rem; font-weight: 600; color: #e0f0ea;
    margin: 32px 0 16px 0; display: flex; align-items: center; gap: 10px;
}
.section-title::after { content: ''; flex: 1; height: 1px; background: #0d2e1e; margin-left: 12px; }

.page-header { padding: 28px 0 8px 0; border-bottom: 1px solid #0d2e1e; margin-bottom: 24px; }
.page-header h1 { font-size: 1.9rem; font-weight: 700; color: #e0f0ea; margin: 0; }
.page-header p { color: #3d7a5e; font-size: 0.9rem; margin: 6px 0 0 0; }

.insight-box {
    background: linear-gradient(135deg, #002b1a66 0%, #00102066 100%);
    border: 1px solid #0d2e1e;
    border-left: 4px solid #00c853;
    border-radius: 10px;
    padding: 16px 20px; margin-bottom: 12px;
    font-size: 0.88rem; color: #7aab90; line-height: 1.6;
    backdrop-filter: blur(8px);
}
.insight-box strong { color: #e0f0ea; }

.pred-positive {
    background: linear-gradient(135deg, #002b1a 0%, #001020 100%);
    border: 1px solid #00c85344; border-radius: 14px; padding: 28px; text-align: center;
}
.pred-negative {
    background: linear-gradient(135deg, #2b0000 0%, #0a0010 100%);
    border: 1px solid #ff3b3b44; border-radius: 14px; padding: 28px; text-align: center;
}
.pred-emoji { font-size: 3.5rem; margin-bottom: 8px; }
.pred-label-pos { font-size: 1.4rem; font-weight: 700; color: #00e587; }
.pred-label-neg { font-size: 1.4rem; font-weight: 700; color: #ff3b3b; }

[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

.stTextArea textarea {
    background: #001a0e99 !important; border: 1px solid #00c85344 !important;
    color: #e0f0ea !important; border-radius: 10px !important; font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus { border-color: #00e587 !important; box-shadow: 0 0 0 2px #00e58722 !important; }

.stButton > button {
    background: linear-gradient(90deg, #00c853, #0091ea) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    font-weight: 600 !important; padding: 12px 32px !important; font-size: 0.9rem !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; transform: translateY(-2px) !important; }

.stSelectbox > div > div {
    background: #001a0e99 !important; border-color: #00c85344 !important;
    color: #e0f0ea !important; border-radius: 10px !important;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #00c853, #0091ea) !important; border-radius: 4px !important;
}

.about-card {
    background: linear-gradient(135deg, #002b1a66 0%, #00102066 100%);
    border: 1px solid #00c85333; border-radius: 14px; padding: 24px; height: 100%;
}
.about-card h3 { color: #00e587; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; margin: 0 0 12px 0; }
.about-card p, .about-card li { color: #7aab90; font-size: 0.88rem; line-height: 1.7; }
.about-card ul { padding-left: 16px; margin: 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MATPLOTLIB THEME
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#001a0e",
    "axes.facecolor":   "#001a0e",
    "axes.edgecolor":   "#00c85333",
    "axes.labelcolor":  "#7aab90",
    "xtick.color":      "#3d7a5e",
    "ytick.color":      "#3d7a5e",
    "text.color":       "#e0f0ea",
    "grid.color":       "#00c85322",
    "grid.alpha":       0.6,
})

# ─────────────────────────────────────────────
#  PREPROCESSING (sama persis dengan notebook)
# ─────────────────────────────────────────────
slangwords = {"@": "di", "abis": "habis", "bgt": "banget", "masi": "masih", "plis": "tolong",
              "pls": "tolong", "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
              "ngga": "tidak", "tdk": "tidak", "aja": "saja", "aj": "saja", "jg": "juga",
              "yg": "yang", "dgn": "dengan", "utk": "untuk", "dr": "dari", "dri": "dari",
              "krn": "karena", "karna": "karena", "sdh": "sudah", "udah": "sudah", "ud": "sudah",
              "blm": "belum", "blum": "belum", "lum": "belum", "tp": "tapi", "tpi": "tapi",
              "bkn": "bukan", "sm": "sama", "sma": "sama", "sy": "saya", "aku": "saya",
              "gw": "saya", "gue": "saya", "km": "kamu", "lo": "kamu", "lu": "kamu",
              "klo": "kalau", "kl": "kalau", "klau": "kalau", "kalo": "kalau",
              "bngt": "banget", "bgt": "banget", "bgtt": "banget", "ok": "oke", "oke": "oke",
              "thx": "terima kasih", "makasih": "terima kasih", "thanks": "terima kasih",
              "mantep": "mantap", "keren": "keren", "bgus": "bagus", "bgs": "bagus",
              "lmbt": "lambat", "lemot": "lambat", "eror": "error", "erorr": "error",
              "aplikasinya": "aplikasi", "appnya": "aplikasi", "applikasi": "aplikasi",
              "susah": "sulit", "ribet": "rumit", "mending": "lebih baik", "cape": "capek"}

@st.cache_resource
def init_nlp():
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    stop_id = set(stopwords.words('indonesian'))
    stop_en = set(stopwords.words('english'))
    stop_id.update(stop_en)
    stop_id.update(['iya','yaa','nya','na','sih','ku','di','ga','ya','gaa','loh','kah','woi','woii','woy'])
    negasi = {'tidak','tak','bukan','belum','jangan'}
    stop_id -= negasi
    return stemmer, stop_id

stemmer, listStopwords = init_nlp()

def cleaningText(text):
    text = str(text)
    text = re.sub(r'@[A-Za-z0-9_]+', ' ', text)
    text = re.sub(r'#[A-Za-z0-9_]+', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'RT[\s]+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def casefoldingText(text): return text.lower()

def fix_slangwords(text):
    words = text.split()
    return " ".join([slangwords.get(w.lower(), w) for w in words])

def tokenizingText(text): return text.split()

def filteringText(tokens):
    return [t for t in tokens if t not in listStopwords]

def toSentence(tokens): return " ".join(tokens)

def stemmingText(text): return stemmer.stem(text)

def full_preprocess(text):
    text = cleaningText(text)
    text = casefoldingText(text)
    text = fix_slangwords(text)
    tokens = tokenizingText(text)
    tokens = filteringText(tokens)
    text = toSentence(tokens)
    text = stemmingText(text)
    return text

# ─────────────────────────────────────────────
#  DATA & MODEL
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("label_JKNMobile.csv")

@st.cache_resource
def load_model():
    model = joblib.load("naive_bayes_model.pkl")
    tfidf = joblib.load("tfidf.pkl")
    return model, tfidf

df      = load_data()
model, tfidf = load_model()

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 28px 0;">
        <div style="display:flex; justify-content:center; margin-bottom:8px;">
            <svg width="56" height="56" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="jg1" x1="0" y1="0" x2="56" y2="56" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#00c853"/>
                        <stop offset="50%" stop-color="#0091ea"/>
                        <stop offset="100%" stop-color="#00e5c8"/>
                    </linearGradient>
                </defs>
                <path d="M28 6L10 14V28C10 38.5 17.5 48 28 51C38.5 48 46 38.5 46 28V14L28 6Z"
                      fill="url(#jg1)" opacity="0.15"/>
                <path d="M28 6L10 14V28C10 38.5 17.5 48 28 51C38.5 48 46 38.5 46 28V14L28 6Z"
                      stroke="url(#jg1)" stroke-width="2" fill="none"/>
                <rect x="24" y="18" width="8" height="20" rx="2" fill="url(#jg1)" opacity="0.9"/>
                <rect x="18" y="24" width="20" height="8" rx="2" fill="url(#jg1)" opacity="0.9"/>
                <circle cx="28" cy="8" r="2" fill="#00c853" opacity="0.8"/>
                <circle cx="44" cy="22" r="1.5" fill="#00e5c8" opacity="0.7"/>
                <circle cx="28" cy="50" r="2" fill="#0091ea" opacity="0.8"/>
                <circle cx="12" cy="22" r="1.5" fill="#00c853" opacity="0.6"/>
            </svg>
        </div>
        <div style="font-weight:700; font-size:1.05rem; background:linear-gradient(90deg,#00c853,#0091ea,#00e5c8); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-top:2px;">JKN Mobile Analytics</div>
        <div style="font-size:0.72rem; color:#3d7a5e; margin-top:2px;">Sentiment Intelligence Dashboard</div>
        <div style="font-size:0.65rem; color:#00c85388; margin-top:4px;">⚡ BPJS Kesehatan · Google Play</div>
    </div>
    """, unsafe_allow_html=True)

    menu = st.radio(
        "Navigasi",
        ["🏠  Dashboard", "☁️  WordCloud", "🎯  Evaluasi Model", "🤖  Prediksi", "📄  Dataset", "📚  Tentang"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div style="margin-top:auto; padding: 20px 0 8px 0; border-top:1px solid #0d2e1e;">
        <div style="font-size:0.72rem; color:#3d7a5e; text-align:center;">
            Naive Bayes · TF-IDF · Sastrawi
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SHARED DATA
# ─────────────────────────────────────────────
total   = len(df)
positif = int((df['sentiment'] == 1).sum())
negatif = int((df['sentiment'] == 0).sum())
pct_pos = positif / total * 100
pct_neg = negatif / total * 100

CM = np.array([[1377, 208], [324, 4091]])

# ══════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════
if "Dashboard" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>🏠 Dashboard Analisis Sentimen</h1>
        <p>Gambaran umum distribusi sentimen ulasan pengguna — JKN Mobile (BPJS Kesehatan)</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "📊", f"{total:,}",   "Total Ulasan",      "#00e5c8"),
        (c2, "😊", f"{positif:,}", "Sentimen Positif",  "#00c853"),
        (c3, "😞", f"{negatif:,}", "Sentimen Negatif",  "#ff3b3b"),
        (c4, "🎯", "91.13%",       "Akurasi Model",     "#f5c518"),
    ]
    for col, icon, value, label, color in cards:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="--accent:{color}">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value" style="color:{color}">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Distribusi Sentimen</div>', unsafe_allow_html=True)
    col_chart, col_info = st.columns([3, 2], gap="large")

    with col_chart:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        ax = axes[0]
        bars = ax.bar(["Positif", "Negatif"], [positif, negatif],
                      color=["#00c853", "#ff3b3b"], width=0.45, edgecolor="none", zorder=3)
        ax.set_ylabel("Jumlah Ulasan", fontsize=9)
        ax.set_title("Distribusi Kelas", fontsize=10, fontweight='600', pad=12)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 40,
                    f"{int(bar.get_height()):,}", ha='center', va='bottom',
                    fontsize=9, color='#e0f0ea', fontweight='600')

        ax2 = axes[1]
        wedges, texts, autotexts = ax2.pie(
            [positif, negatif], labels=["Positif", "Negatif"],
            colors=["#00c853", "#ff3b3b"], autopct="%1.1f%%", startangle=90,
            wedgeprops=dict(edgecolor="#001a0e", linewidth=2), pctdistance=0.75)
        for at in autotexts: at.set_color("#e0f0ea"); at.set_fontsize(9); at.set_fontweight('600')
        for t in texts:      t.set_color("#7aab90"); t.set_fontsize(9)
        ax2.set_title("Proporsi Kelas", fontsize=10, fontweight='600', pad=12)

        fig.tight_layout(pad=2)
        st.pyplot(fig)

    with col_info:
        st.markdown(f"""
        <div class="insight-box">
            <strong>📌 Komposisi Dataset</strong><br>
            Dataset berisi ulasan aplikasi JKN Mobile dari Google Play Store yang dilabeli ke dalam dua kelas sentimen berdasarkan rating bintang.
        </div>
        <div class="insight-box">
            <strong>😊 Positif — {pct_pos:.1f}%</strong><br>
            Pengguna puas dengan kemudahan pendaftaran, cek status BPJS, antrean online, dan akses informasi faskes.
        </div>
        <div class="insight-box" style="border-left-color:#ff3b3b">
            <strong>😞 Negatif — {pct_neg:.1f}%</strong><br>
            Keluhan umumnya seputar server sering down, tidak bisa login, antrean online yang lambat, dan fitur sulit digunakan.
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PAGE: WORDCLOUD
# ══════════════════════════════════════════════
elif "WordCloud" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>☁️ Word Cloud Visualisasi</h1>
        <p>Kata-kata yang paling sering muncul dalam ulasan positif dan negatif JKN Mobile</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["😊  Ulasan Positif", "😞  Ulasan Negatif"])

    def make_wordcloud(text, colormap, bg="#001a0e"):
        return WordCloud(width=1000, height=420, background_color=bg,
                         colormap=colormap, max_words=120,
                         prefer_horizontal=0.85, collocations=False, margin=8).generate(text)

    col_text = 'clean_text' if 'clean_text' in df.columns else 'content'

    with tab1:
        positive_text = " ".join(df[df['sentiment'] == 1][col_text].dropna())
        wc = make_wordcloud(positive_text, "Greens")
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc, interpolation='bilinear'); ax.axis("off")
        fig.patch.set_facecolor("#001a0e"); fig.tight_layout(pad=0)
        st.pyplot(fig)

        words = positive_text.lower().split()
        top_words = Counter(words).most_common(10)
        st.markdown('<div class="section-title">Top 10 Kata — Positif</div>', unsafe_allow_html=True)
        tw_df = pd.DataFrame(top_words, columns=["Kata", "Frekuensi"])
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        ax2.barh(tw_df["Kata"][::-1], tw_df["Frekuensi"][::-1], color="#00c853", edgecolor="none")
        ax2.set_xlabel("Frekuensi", fontsize=9); ax2.xaxis.grid(True); ax2.set_axisbelow(True)
        ax2.spines[['top','right','bottom']].set_visible(False); fig2.tight_layout()
        st.pyplot(fig2)

    with tab2:
        negative_text = " ".join(df[df['sentiment'] == 0][col_text].dropna())
        wc = make_wordcloud(negative_text, "Reds")
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc, interpolation='bilinear'); ax.axis("off")
        fig.patch.set_facecolor("#001a0e"); fig.tight_layout(pad=0)
        st.pyplot(fig)

        words = negative_text.lower().split()
        top_words = Counter(words).most_common(10)
        st.markdown('<div class="section-title">Top 10 Kata — Negatif</div>', unsafe_allow_html=True)
        tw_df = pd.DataFrame(top_words, columns=["Kata", "Frekuensi"])
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        ax2.barh(tw_df["Kata"][::-1], tw_df["Frekuensi"][::-1], color="#ff3b3b", edgecolor="none")
        ax2.set_xlabel("Frekuensi", fontsize=9); ax2.xaxis.grid(True); ax2.set_axisbelow(True)
        ax2.spines[['top','right','bottom']].set_visible(False); fig2.tight_layout()
        st.pyplot(fig2)

# ══════════════════════════════════════════════
#  PAGE: EVALUASI MODEL
# ══════════════════════════════════════════════
elif "Evaluasi" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>🎯 Evaluasi Model</h1>
        <p>Performa model Naive Bayes pada data uji ulasan JKN Mobile</p>
    </div>
    """, unsafe_allow_html=True)

    TP, FN = CM[1][1], CM[1][0]
    FP, TN = CM[0][1], CM[0][0]
    accuracy  = (TP + TN) / CM.sum()
    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    f1        = 2 * precision * recall / (precision + recall)

    m1, m2, m3, m4 = st.columns(4)
    for col, label, val, color in [
        (m1, "Accuracy",  f"{accuracy*100:.2f}%",  "#f5c518"),
        (m2, "Precision", f"{precision*100:.2f}%", "#00c853"),
        (m3, "Recall",    f"{recall*100:.2f}%",    "#0091ea"),
        (m4, "F1-Score",  f"{f1*100:.2f}%",        "#00e5c8"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="--accent:{color}">
                <div class="metric-value" style="color:{color}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
    col_cm, col_report = st.columns([1, 1], gap="large")

    with col_cm:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(CM, annot=True, fmt='d', cmap='Greens', linewidths=1.5,
                    linecolor="#001a0e", cbar=False, ax=ax,
                    annot_kws={"size": 14, "weight": "bold", "color": "#001a0e"})
        ax.set_xlabel("Predicted Label", fontsize=10, labelpad=8)
        ax.set_ylabel("Actual Label", fontsize=10, labelpad=8)
        ax.set_xticklabels(["Negatif", "Positif"], fontsize=9)
        ax.set_yticklabels(["Negatif", "Positif"], fontsize=9, rotation=0)
        fig.tight_layout(); st.pyplot(fig)

    with col_report:
        st.markdown("""
        <div class="insight-box">
            <strong>True Positive (TP)</strong> — 4,091<br>
            Ulasan positif JKN Mobile yang diprediksi benar sebagai positif.
        </div>
        <div class="insight-box">
            <strong>True Negative (TN)</strong> — 1,377<br>
            Ulasan negatif JKN Mobile yang diprediksi benar sebagai negatif.
        </div>
        <div class="insight-box" style="border-left-color:#ff3b3b">
            <strong>False Positive (FP)</strong> — 208<br>
            Ulasan negatif yang keliru diprediksi sebagai positif.
        </div>
        <div class="insight-box" style="border-left-color:#ff3b3b">
            <strong>False Negative (FN)</strong> — 324<br>
            Ulasan positif yang keliru diprediksi sebagai negatif.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Laporan Per Kelas</div>', unsafe_allow_html=True)
    report_data = {
        "Kelas":     ["Negatif (0)", "Positif (1)"],
        "Precision": [f"{TN/(TN+FN)*100:.1f}%", f"{precision*100:.1f}%"],
        "Recall":    [f"{TN/(TN+FP)*100:.1f}%",  f"{recall*100:.1f}%"],
        "F1-Score":  ["—", f"{f1*100:.1f}%"],
        "Support":   [TN+FP, TP+FN],
    }
    st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
#  PAGE: PREDIKSI
# ══════════════════════════════════════════════
elif "Prediksi" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>🤖 Prediksi Sentimen</h1>
        <p>Masukkan ulasan JKN Mobile untuk diklasifikasikan oleh model</p>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        review = st.text_area(
            "Tulis ulasan di sini…",
            placeholder="Contoh: Antrean online sangat membantu, tidak perlu datang pagi-pagi ke puskesmas!",
            height=180
        )
        examples = [
            "Aplikasi sangat membantu untuk cek status BPJS dan cari faskes terdekat",
            "Server sering down, tidak bisa login padahal sudah ganti password berkali-kali",
            "Fitur antrean online sangat memudahkan, tidak perlu menunggu lama",
            "Aplikasi lemot dan sering error saat mau daftar antrean puskesmas",
            "Mudah digunakan dan informasi peserta BPJS lengkap sekali",
        ]
        st.markdown("<div style='font-size:0.8rem; color:#3d7a5e; margin:12px 0 6px 0;'>✨ Coba contoh ulasan:</div>", unsafe_allow_html=True)
        for ex in examples:
            if st.button(ex[:52] + "…" if len(ex) > 52 else ex, key=ex):
                review = ex
        predict_btn = st.button("🔍  Analisis Sentimen", use_container_width=True)

    with col_result:
        if predict_btn and review.strip():
            clean = full_preprocess(review)
            vector = tfidf.transform([clean])
            pred   = model.predict(vector)[0]
            prob   = model.predict_proba(vector)[0]
            confidence = max(prob) * 100

            if pred == 1:
                st.markdown(f"""
                <div class="pred-positive">
                    <div class="pred-emoji">😊</div>
                    <div class="pred-label-pos">Sentimen Positif</div>
                    <div style="color:#3d7a5e; font-size:0.82rem; margin-top:6px;">
                        Model yakin ulasan ini mengandung sentimen positif terhadap JKN Mobile
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-negative">
                    <div class="pred-emoji">😞</div>
                    <div class="pred-label-neg">Sentimen Negatif</div>
                    <div style="color:#7a3d3d; font-size:0.82rem; margin-top:6px;">
                        Model yakin ulasan ini mengandung sentimen negatif terhadap JKN Mobile
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:20px;">
                <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                    <span style="font-size:0.82rem; color:#7aab90; font-weight:500;">Confidence Score</span>
                    <span style="font-size:0.9rem; color:#e0f0ea; font-weight:700;">{confidence:.1f}%</span>
                </div>
            </div>""", unsafe_allow_html=True)
            st.progress(confidence / 100)

            fig, ax = plt.subplots(figsize=(5, 1.5))
            bars = ax.barh(["Negatif", "Positif"], [prob[0]*100, prob[1]*100],
                           color=["#ff3b3b", "#00c853"], edgecolor="none", height=0.45)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probabilitas (%)", fontsize=8)
            ax.spines[['top','right','bottom']].set_visible(False)
            for bar, p in zip(bars, [prob[0]*100, prob[1]*100]):
                ax.text(p + 1, bar.get_y() + bar.get_height()/2,
                        f"{p:.1f}%", va='center', fontsize=8, color='#e0f0ea')
            fig.tight_layout(); st.pyplot(fig)

            with st.expander("🔍 Lihat teks setelah preprocessing"):
                st.code(clean, language="text")

        elif predict_btn and not review.strip():
            st.warning("⚠️ Masukkan ulasan terlebih dahulu.")
        else:
            st.markdown("""
            <div style="text-align:center; padding:60px 20px; color:#3d7a5e;">
                <div style="font-size:3rem; margin-bottom:12px;">🏥</div>
                <div style="font-size:0.88rem;">Hasil prediksi akan muncul di sini</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PAGE: DATASET
# ══════════════════════════════════════════════
elif "Dataset" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>📄 Dataset Explorer</h1>
        <p>Jelajahi dan filter dataset ulasan JKN Mobile — BPJS Kesehatan</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1: search_term = st.text_input("🔍 Cari kata dalam ulasan", placeholder="Ketik kata kunci…")
    with c2: pilihan = st.selectbox("Filter Sentimen", ["Semua", "Positif 😊", "Negatif 😞"])
    with c3: n_rows  = st.selectbox("Tampilkan", [50, 100, 200, 500, "Semua"], index=1)

    data = df.copy()
    if "Positif" in pilihan: data = data[data['sentiment'] == 1]
    elif "Negatif" in pilihan: data = data[data['sentiment'] == 0]
    if search_term: data = data[data['content'].str.contains(search_term, case=False, na=False)]
    if n_rows != "Semua": data = data.head(int(n_rows))

    st.markdown(f"""
    <div style="font-size:0.82rem; color:#3d7a5e; margin-bottom:12px;">
        Menampilkan <strong style="color:#e0f0ea">{len(data):,}</strong> baris
    </div>""", unsafe_allow_html=True)

    st.dataframe(data.reset_index(drop=True), use_container_width=True, height=480)
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️  Download CSV", data=csv,
                       file_name="jkn_mobile_filtered.csv", mime="text/csv")

# ══════════════════════════════════════════════
#  PAGE: TENTANG
# ══════════════════════════════════════════════
elif "Tentang" in menu:

    st.markdown("""
    <div class="page-header">
        <h1>📚 Tentang Penelitian</h1>
        <p>Informasi metodologi dan detail teknis proyek analisis sentimen JKN Mobile</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
        <div class="about-card">
            <h3>🎯 Tujuan Penelitian</h3>
            <p>Mengklasifikasikan sentimen ulasan pengguna aplikasi
            <strong style="color:#00c853">JKN Mobile (BPJS Kesehatan)</strong>
            dari Google Play Store ke dalam dua kelas:
            <strong style="color:#00c853">positif</strong> dan
            <strong style="color:#ff3b3b">negatif</strong>, untuk membantu memahami
            persepsi masyarakat terhadap layanan kesehatan digital pemerintah.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="about-card">
            <h3>📊 Dataset</h3>
            <ul>
                <li>Sumber: Google Play Store</li>
                <li>Aplikasi: <strong style="color:#e0f0ea">Mobile JKN — BPJS Kesehatan</strong></li>
                <li>Total: <strong style="color:#e0f0ea">30.000 ulasan</strong></li>
                <li>Label: Positif (⭐3-5) & Negatif (⭐1-2)</li>
                <li>File: <code>label_JKNMobile.csv</code></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown("""
        <div class="about-card">
            <h3>⚙️ Pipeline NLP</h3>
            <ul>
                <li>Cleaning: hapus mention, URL, angka, karakter khusus</li>
                <li>Case Folding → Normalisasi Slangword</li>
                <li>Tokenisasi → Stopword Removal</li>
                <li>Stemming: <strong style="color:#e0f0ea">Sastrawi</strong></li>
                <li>Ekstraksi fitur: <strong style="color:#e0f0ea">TF-IDF (ngram 1,2 · max 5000)</strong></li>
                <li>Classifier: <strong style="color:#e0f0ea">Multinomial Naive Bayes</strong></li>
                <li>Validasi: train-test split 80:20</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="about-card">
            <h3>📈 Hasil Evaluasi</h3>
            <ul>
                <li>Accuracy: <strong style="color:#f5c518">91.13%</strong></li>
                <li>Precision: <strong style="color:#00c853">95.16%</strong></li>
                <li>Recall: <strong style="color:#0091ea">92.66%</strong></li>
                <li>F1-Score: <strong style="color:#00e5c8">93.89%</strong></li>
                <li>TP: 4091 · TN: 1377 · FP: 208 · FN: 324</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background:linear-gradient(135deg,#002b1a66,#00102066); border:1px solid #00c85333; border-radius:14px; padding:20px 24px; text-align:center;">
        <span style="font-size:0.8rem; color:#3d7a5e;">
            Dibuat dengan ❤️ menggunakan Streamlit · Naive Bayes · TF-IDF · Sastrawi · BPJS Kesehatan
        </span>
    </div>
    """, unsafe_allow_html=True)
