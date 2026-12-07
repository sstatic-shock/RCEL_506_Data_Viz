import re, time, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import spacy
import plotly.express as px
import plotly.graph_objects as go
from deep_translator import GoogleTranslator, MyMemoryTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

st.set_page_config(page_title="Argentina Data Center PCA & UMAP", layout="wide")
st.title("Argentina Data Center Sentiment — Interactive TF-IDF PCA & 3D UMAP Explorer")

SEGMENT_LABELS = {
    "outlet_post": "News & Official Outlets",
    "verified_opinion": "Verified Voices (≥2K)",
    "general_public": "Independent Public",
    "news_quote": "News Commentators",
    "news_reply": "Direct News Replies",
    "news_thread": "Comment-Section Debates",
}

AGENDA_SETTER_CODES = {"outlet_post", "verified_opinion"}

FAMILY_COLORS = {
    "Agenda-Setters": "#E8731A",
    "Public Reaction": "#2E5BBA",
}

SEGMENT_COLORS = {
    "News & Official Outlets": "#E8731A",
    "Verified Voices (≥2K)": "#F59E0B",
    "Independent Public": "#3B71CA",
    "News Commentators": "#6C9AE2",
    "Direct News Replies": "#1E3A8A",
    "Comment-Section Debates": "#0EA5E9",
}

SEGMENT_LEGEND_LABELS = {
    "News & Official Outlets": "Agenda-Setters · News & Official Outlets",
    "Verified Voices (≥2K)": "Agenda-Setters · Verified Voices (≥2K)",
    "Independent Public": "Public Reaction · Independent Public",
    "News Commentators": "Public Reaction · News Commentators",
    "Direct News Replies": "Public Reaction · Direct News Replies",
    "Comment-Section Debates": "Public Reaction · Comment-Section Debates",
}

PCA_PLOT_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"],
}

def apply_pca_nav_layout(fig_obj):
    fig_obj.update_layout(
        dragmode="pan",
        hovermode="closest",
        height=650,
        xaxis=dict(fixedrange=False, showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1),
        yaxis=dict(fixedrange=False, showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1),
    )
    return fig_obj

BASE_DIR = Path(__file__).resolve().parent
default_csv = BASE_DIR / "dc_tweets_raw_rows.csv"
uploaded_file = st.sidebar.file_uploader("Upload raw tweets CSV (optional)", type=["csv"])

@st.cache_data(show_spinner=False)
def translate_tweet(text):
    clean_t = re.sub(r"https?://\S+", "", str(text)).strip()
    if not clean_t:
        return "[No translatable text]"
    for translator in (
        lambda t: MyMemoryTranslator(source="es-ES", target="en-US").translate(t[:500]),
        lambda t: GoogleTranslator(source="es", target="en").translate(t),
    ):
        try:
            res = translator(clean_t)
            if res:
                return res
        except Exception:
            continue
    return "[Translation rate-limited by host IP — original Spanish shown above]"

@st.cache_data
def load_and_compute_pca(file_source):
    raw = pd.read_csv(file_source)
    if "english_text" not in raw.columns:
        raw["english_text"] = ""
    raw["english_text"] = raw["english_text"].fillna("").astype(str)

    nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
    my_stops = {"data","datar","center","centers","datacenter","datacenters","centro","centros","dato","datos","computo","argentina","argentino","argentinos","proyecto","ia","vo","vos","sos","https","http","co","t","amp","the","and","to","in","of","is","for","that","with","this","are","ano","anos"}
    plain = lambda s: "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if unicodedata.category(c) != "Mn")
    stops = {plain(w) for w in nlp.Defaults.stop_words} | my_stops
    phrases = ["vaca muerta","rio negro","buenos aires","sierra grande","bahia blanca","tierra del fuego","sur energy","energia renovable","energias renovables"]
    phrase_rx = [(re.compile(rf"\b{re.escape(p)}\b", re.I), p.replace(" ", "_")) for p in sorted(phrases, key=len, reverse=True)]
    ia
