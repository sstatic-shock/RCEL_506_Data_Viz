import re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import spacy
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Argentina Data Center PCA", layout="wide")
st.title("Argentina Data Center Sentiment — Interactive TF-IDF PCA Explorer")

TEMAS = {
    "AI & Technology": ["openai", "tecnologico", "infraestructura"],
    "Energy & Resources": ["energia", "nuclear", "agua", "vaca_muerta", "energetico", "gas", "electrico", "capacidad", "recurso", "mega", "demanda", "generar", "sur_energy"],
    "Economy & Investment": ["inversion", "millon", "empresa", "rigi", "super rigi", "desarrollo", "invertir", "plan", "dolares", "mercado", "mil"],
    "Politics & Governance": ["milei", "gobierno", "presidente", "nacional"],
    "Territory & Scope": ["patagonia", "mundo", "tierra", "global", "local", "futuro"],
    "Actions & Other": ["construir", "venir", "instalar", "anunciar", "necesitar", "buscar", "super", "quedar", "querer", "convertir", "llegar"],
}
tema_de = {t: tema for tema, lista in TEMAS.items() for t in lista}

BASE_DIR = Path(__file__).resolve().parent
default_csv = BASE_DIR / "dc_tweets_raw_rows.csv"
uploaded_file = st.sidebar.file_uploader("Upload raw tweets CSV (optional)", type=["csv"])

@st.cache_data
def load_and_compute_pca(file_source):
    raw = pd.read_csv(file_source)
    nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
    my_stops = {"data","datar","center","centers","datacenter","datacenters","centro","centros","dato","datos","computo","argentina","argentino","argentinos","proyecto","ia","vo","vos","sos","https","http","co","t","amp","the","and","to","in","of","is","for","that","with","this","are","ano","anos"}
    plain = lambda s: "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if unicodedata.category(c) != "Mn")
    stops = {plain(w) for w in nlp.Defaults.stop_words} | my_stops
    phrases = ["vaca muerta","rio negro","buenos aires","sierra grande","bahia blanca","tierra del fuego","sur energy","energia renovable","energias renovables"]
    phrase_rx = [(re.compile(rf"\b{re.escape(p)}\b", re.I), p.replace(" ", "_")) for p in sorted(phrases, key=len, reverse=True)]
    ia_rx = re.compile(r"\binteligencias?\s+artificial(?:es)?\b|\bartificial\s+intell?igence\b|\bi\.?\s?a\.?\b|\ba\.?\s?i\.?\b|\bai\b", re.I)

    raw["visible"] = raw["text"].fillna("").apply(lambda t: re.sub(r"https?://\S+", "", t).strip())
    df = raw[(raw["lang"] == "es") & (raw["visible"].str.len() >= 25)].drop_duplicates(subset=["visible"]).copy()

    def clean(txt):
        txt = ia_rx.sub(" IA ", re.sub(r"https?://\S+|@\w+|#|\b\d+\b", "", plain(txt)))
        for rx, j in phrase_rx: txt = rx.sub(j, txt)
        return " ".join(plain(t.lemma_.split()[0]) for t in nlp(txt) if (t.is_alpha or "_" in t.text) and plain(t.lemma_.split()[0]) not in stops)

    df["text_clean"] = df["text"].apply(clean)
    df = df[df["text_clean"].str.len() >= 30].reset_index(drop=True)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.8, sublinear_tf=True)
    Xt_all = tfidf.fit_transform(df["text_clean"])
    S = cosine_similarity(Xt_all)
    np.fill_diagonal(S, 0)
    keep = np.ones(S.shape[0], dtype=bool)
    for j in range(S.shape[0]):
        if (S[:j, j][keep[:j]] > 0.8).any(): keep[j] = False
    df, Xt = df[keep].reset_index(drop=True), Xt_all[keep]

    pca = PCA(n_components=50, random_state=42)
    Z = pca.fit_transform(Xt.toarray())
    terms = tfidf.get_feature_names_out()
    mean_w = np.asarray(Xt.mean(axis=0)).ravel()

    Xt_csr = Xt.tocsr()
    top_terms_per_tweet = []
    tweet_term_weights = []
    for i in range(Xt_csr.shape[0]):
        row = Xt_csr.getrow(i)
        if row.nnz == 0:
            top_terms_per_tweet.append("")
            tweet_term_weights.append({})
        else:
            order = np.argsort(row.data)[::-1]
            top_terms_per_tweet.append(", ".join(f"{terms[row.indices[k]]} ({row.data[k]:.2f})" for k in order[:8]))
            tweet_term_weights.append({terms[row.indices[k]]: float(row.data[k]) for k
