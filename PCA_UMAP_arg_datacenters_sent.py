import re, time, unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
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

def _google_gtx_fallback(chunk):
    resp = requests.get(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "es", "tl": "en", "dt": "t", "q": chunk},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=8,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(part[0] for part in data[0] if part and part[0]).strip()

def _translate_single_chunk(chunk):
    for fn in (
        _google_gtx_fallback,
        lambda t: GoogleTranslator(source="es", target="en").translate(t),
        lambda t: MyMemoryTranslator(source="es-ES", target="en-US").translate(t[:480]),
    ):
        for attempt in range(3):
            try:
                res = fn(chunk)
                if res and "MYMEMORY WARNING" not in res and res.strip().lower() != chunk.strip().lower():
                    return res.strip()
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    return ""

def translate_tweet(text):
    clean_t = re.sub(r"https?://\S+", "", str(text)).strip()
    if not clean_t:
        return "[No translatable text]"
    chunks = [clean_t[i:i+450] for i in range(0, len(clean_t), 450)]
    out_chunks = [_translate_single_chunk(c) for c in chunks]
    joined = " ".join(c for c in out_chunks if c).strip()
    return joined if joined else "[Translation blocked on cloud IP — pre-translate CSV locally]"

@st.cache_data(show_spinner="Translating TF-IDF vocabulary...")
def translate_tfidf_terms(term_list):
    unique_terms = [str(t) for t in dict.fromkeys(term_list) if str(t).strip()]
    query_map = {t: t.replace("_", " ") for t in unique_terms}
    unique_queries = list(set(query_map.values()))

    translated_queries = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_translate_single_chunk, q): q for q in unique_queries}
        for fut in as_completed(futures):
            q = futures[fut]
            res = fut.result()
            translated_queries[q] = res.lower() if res else q

    term_display = {}
    for orig_t in unique_terms:
        q = query_map[orig_t]
        en_t = translated_queries.get(q, q).strip()
        if en_t and en_t.lower() != orig_t.lower() and en_t.lower() != q.lower():
            term_display[orig_t] = f"{orig_t} / {en_t}"
        else:
            term_display[orig_t] = orig_t
    return term_display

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

    n_pcs = min(50, Xt.shape[0], Xt.shape[1])
    pca = PCA(n_components=n_pcs, random_state=42)
    Z = pca.fit_transform(Xt.toarray())
    terms = tfidf.get_feature_names_out()
    mean_w = np.asarray(Xt.mean(axis=0)).ravel()

    term_labels_map = translate_tfidf_terms(terms.tolist())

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
            top_terms_per_tweet.append(
                ", ".join(f"{term_labels_map.get(terms[row.indices[k]], terms[row.indices[k]])} ({row.data[k]:.2f})" for k in order[:8])
            )
            tweet_term_weights.append({terms[row.indices[k]]: float(row.data[k]) for k in order})

    term_df = pd.DataFrame({
        "term": terms,
        "term_display": [term_labels_map.get(t, t) for t in terms],
        "mean_tfidf": mean_w,
        **{f"PC{i+1}": pca.components_[i] for i in range(n_pcs)}
    }).sort_values("mean_tfidf", ascending=False)

    raw_seg = df["source_type"].fillna("general_public").astype(str)
    mapped_seg = raw_seg.map(SEGMENT_LABELS).fillna(raw_seg)

    tweet_df = pd.DataFrame({
        "tweet_id": df["tweet_id"].astype(str),
        "text": df["text"],
        "english_text": df["english_text"],
        "segment_code": raw_seg,
        "segment": mapped_seg,
        "segment_legend": mapped_seg.map(SEGMENT_LEGEND_LABELS).fillna(mapped_seg),
        "family": np.where(raw_seg.isin(AGENDA_SETTER_CODES), "Agenda-Setters", "Public Reaction"),
        "top_tfidf_terms": top_terms_per_tweet,
        "term_weights": tweet_term_weights,
        **{f"PC{i+1}": Z[:, i] for i in range(n_pcs)}
    })
    return raw, term_df, tweet_df, Xt_csr, terms, term_labels_map, Z, pca.explained_variance_ratio_, pca.singular_values_, n_pcs

@st.cache_data(show_spinner="Computing 3D UMAP manifold on 50 PCs...")
def compute_umap_3d(_Z, n_rows, n_neighbors=15, min_dist=0.1):
    effective_neighbors = min(n_neighbors, max(2, n_rows - 1))
    reducer = UMAP(
        n_components=3,
        n_neighbors=effective_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(_Z)

if not default_csv.exists():
    st.error(f"Missing `{default_csv}`. Commit `dc_tweets_raw_rows.csv` to the repository root.")
    st.stop()

raw_df, term_df, tweet_df, Xt_csr, terms, term_labels_map, Z, var_ratio, sing_vals, n_pcs = load_and_compute_pca(default_csv)

# Refresh term labels dynamically so cached DataFrames always reflect term / translation formatting
term_df["term_display"] = term_df["term"].map(term_labels_map).fillna(term_df["term"])
tweet_df["top_tfidf_terms"] = [
    ", ".join(
        f"{term_labels_map.get(k, k)} ({v:.2f})"
        for k, v in sorted(tw.items(), key=lambda x: x[1], reverse=True)[:8]
    )
    for tw in tweet_df["term_weights"]
]

# 1. Sidebar Controls — Tweet Inspection, Source Type Filter & Term Controls
st.sidebar.subheader("Inspect Specific Tweet")
available_segments = [s for s in SEGMENT_LABELS.values() if s in tweet_df["segment"].unique()]
chosen_segments = st.sidebar.multiselect(
    "Filter by Source Type",
    available_segments,
    default=available_segments,
)
search_q = st.sidebar.text_input("Filter tweets by keyword", "")

filtered_tweets = tweet_df[tweet_df["segment"].isin(chosen_segments)].copy()
if search_q:
    filtered_tweets = filtered_tweets[filtered_tweets["text"].str.contains(search_q, case=False, na=False)]

tweet_options = [f"[{r.tweet_id}] [{r.segment}] {r.text[:60]}..." for _, r in filtered_tweets.iterrows()]
selected_label = st.sidebar.selectbox("Select a Tweet", tweet_options) if tweet_options else None

only_tweet_terms = st.sidebar.checkbox("Show only terms in selected tweet", value=True)
top_n = st.sidebar.slider("Top Corpus Terms (when unchecked)", 30, 300, 150, disabled=only_tweet_terms)

# 2. Sidebar Controls — PCA Axes
st.sidebar.markdown("---")
st.sidebar.subheader("PCA Axis Controls")
pc_options = [f"PC{i}" for i in range(1, n_pcs + 1)]
pc_x = st.sidebar.selectbox("X-Axis Component", pc_options, index=0)
pc_y = st.sidebar.selectbox("Y-Axis Component", pc_options, index=1)

# 3. Sidebar Controls — 3D UMAP Manifold Tuning
st.sidebar.markdown("---")
st.sidebar.subheader("3D UMAP Manifold Controls")
umap_neighbors = st.sidebar.slider("UMAP n_neighbors (Local vs Global)", 5, 50, 15, step=1)
umap_min_dist = st.sidebar.slider("UMAP min_dist (Cluster Tightness)", 0.0, 0.99, 0.10, step=0.05)

umap_coords = compute_umap_3d(Z, len(tweet_df), n_neighbors=umap_neighbors, min_dist=umap_min_dist)
tweet_df["UMAP1"] = umap_coords[:, 0]
tweet_df["UMAP2"] = umap_coords[:, 1]
tweet_df["UMAP3"] = umap_coords[:, 2]

sel_row = None
sel_idx = None
translated_text = ""
if selected_label:
    sel_id = selected_label.split("]")[0][1:]
    matched_rows = tweet_df[tweet_df["tweet_id"] == sel_id]
    if not matched_rows.empty:
        sel_idx = matched_rows.index[0]
        sel_row = matched_rows.iloc[0]
        pre_en = str(sel_row["english_text"]).strip()
        is_valid_pre = (
            bool(pre_en)
            and pre_en.lower() != str(sel_row["text"]).strip().lower()
            and not pre_en.startswith("[Translation")
        )
        translated_text = pre_en if is_valid_pre else translate_tweet(sel_row["text"])

ix, iy = int(pc_x[2:]) - 1, int(pc_y[2:]) - 1

if sel_row is not None:
    st.info(
        f"**Selected Tweet ({sel_row['family']} — {sel_row['segment']}):** {sel_row['text']}\n\n"
        f"**English Translation:** {translated_text}\n\n"
        f"**TF-IDF Terms in Tweet:** {sel_row['top_tfidf_terms']}"
    )
    if only_tweet_terms:
        tw_weights = sel_row["term_weights"]
        sub_terms = term_df[term_df["term"].isin(tw_weights.keys())].copy()
        sub_terms["tweet_tfidf"] = sub_terms["term"].map(tw_weights)
        size_col = "tweet_tfidf"
    else:
        sub_terms = term_df.head(top_n).copy()
        size_col = "mean_tfidf"
else:
    sub_terms = term_df.head(top_n).copy()
    size_col = "mean_tfidf"

sub_terms["Direction"] = np.where(
    sub_terms[pc_x] >= 0,
    np.where(sub_terms[pc_y] >= 0, f"+{pc_x} / +{pc_y}", f"+{pc_x} / -{pc_y}"),
    np.where(sub_terms[pc_y] >= 0, f"-{pc_x} / +{pc_y}", f"-{pc_x} / -{pc_y}"),
)
sub_terms["Radial_Magnitude"] = np.hypot(sub_terms[pc_x], sub_terms[pc_y])

tab1, tab2, tab3, tab4 = st.tabs([
    "TF-IDF Matrix & Tweet Inspector",
    "Selected Tweet Terms & Position (PCA)",
    "All Tweets Score Map (PCA)",
    "3D UMAP: Agenda-Setters vs. Public Reaction"
])

with tab1:
    st.caption(
        "Inspect the tweet chosen in the left panel with its source type, complete Spanish text, English translation, "
        "top 15 TF-IDF term weightings, and the TF-IDF matrix across tweets matching the left panel's source-type filter."
    )

    if sel_row is None:
        st.warning("No tweets match the selected source types and keyword filter in the left panel.")
    else:
        st.markdown(f"**Source Type:** `{sel_row['segment']}` (`{sel_row['family']}`) &nbsp;|&nbsp; **Tweet ID:** `{sel_row['tweet_id']}`")
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**Complete Tweet (Spanish)**")
            st.info(sel_row["text"])
        with t_col2:
            st.markdown("**Complete Tweet (English Translation)**")
            st.success(translated_text)

        weights_dict = sel_row["term_weights"]
        if weights_dict:
            weights_df = (
                pd.DataFrame([
                    {"Term": term_labels_map.get(k, k), "TF-IDF Weight": v}
                    for k, v in weights_dict.items()
                ])
                .sort_values("TF-IDF Weight", ascending=False)
                .head(15)
                .reset_index(drop=True)
            )
            w_col1, w_col2 = st.columns([1, 1.3])
            with w_col1:
                st.markdown("**Top 15 Term Weightings in Selected Tweet**")
                st.dataframe(
                    weights_df.style.format({"TF-IDF Weight": "{:.4f}"}),
                    use_container_width=True,
                    height=320,
                )
            with w_col2:
                fig_w = px.bar(
                    weights_df.iloc[::-1],
                    x="TF-IDF Weight",
                    y="Term",
                    orientation="h",
                    title="Top 15 TF-IDF Term Weightings for Chosen Tweet",
                )
                fig_w.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_w, use_container_width=True)
        else:
            st.info("No non-zero TF-IDF terms remain for this tweet after stopword filtering.")

        st.markdown("---")
        st.subheader("TF-IDF Matrix (Filtered Tweets × Top Terms)")
        mc1, mc2 = st.columns(2)
        n_matrix_terms = mc1.slider("Number of Top Corpus Terms (Columns)", 10, 60, 25, key="tfidf_mat_cols")
        max_matrix_rows = mc2.slider("Max Tweets Displayed in Matrix (Rows)", 10, 200, 50, key="tfidf_mat_rows")

        top_term_names = term_df["term"].head(n_matrix_terms).tolist()
        term_to_col = {t: idx for idx, t in enumerate(terms)}
        col_indices = [term_to_col[t] for t in top_term_names if t in term_to_col]
        valid_col_names = [term_labels_map.get(terms[c], terms[c]) for c in col_indices]

        other_indices = [i for i in filtered_tweets.index.tolist() if i != sel_idx][: max(0, max_matrix_rows - 1)]
        display_indices = [sel_idx] + other_indices

        sub_matrix = Xt_csr[display_indices][:, col_indices].toarray()
        sub_meta = tweet_df.loc[display_indices]

        matrix_df = pd.DataFrame(sub_matrix, columns=valid_col_names)
        matrix_df.insert(0, "Source Type", sub_meta["segment"].values)
        matrix_df.insert(1, "Tweet (Spanish)", sub_meta["text"].str.slice(0, 90).values)

        st.dataframe(
            matrix_df.style.background_gradient(subset=valid_col_names, cmap="Blues", vmin=0.0).format({c: "{:.3f}" for c in valid_col_names}),
            use_container_width=True,
            height=450,
        )

with tab2:
    st.caption(
        "Drag to pan and scroll to zoom across the PCA component loadings of the TF-IDF terms inside the selected tweet "
        "(or top corpus terms), colored from light to dark by distance along each directional quadrant alongside the selected tweet's scaled projection (red star). "
        "You can change the orthogonal PC to PC1 (as well as the X-axis PC) using the PCA Axis Controls in the sidebar."
    )
    direction_scales = {
        f"+{pc_x} / +{pc_y}": ([[0.0, "#BFDBFE"], [0.5, "#3B82F6"], [1.0, "#1E3A8A"]], "#2563EB"),
        f"+{pc_x} / -{pc_y}": ([[0.0, "#A7F3D0"], [0.5, "#10B981"], [1.0, "#064E3B"]], "#059669"),
        f"-{pc_x} / +{pc_y}": ([[0.0, "#FDE68A"], [0.5, "#F59E0B"], [1.0, "#78350F"]], "#D97706"),
        f"-{pc_x} / -{pc_y}": ([[0.0, "#FECACA"], [0.5, "#EF4444"], [1.0, "#7F1D1D"]], "#DC2626"),
    }

    fig = go.Figure()
    max_size = sub_terms[size_col].max() if not sub_terms.empty and sub_terms[size_col].max() > 0 else 1.0

    for direction_label, (colorscale_stops, legend_swatch) in direction_scales.items():
        q_df = sub_terms[sub_terms["Direction"] == direction_label].copy()
        if q_df.empty:
            continue
        q_max_mag = max(float(q_df["Radial_Magnitude"].max()), 1e-6)
        q_norm_mag = q_df["Radial_Magnitude"] / q_max_mag
        marker_sizes = np.clip((q_df[size_col] / max_size) * 26 + 8, 8, 34)

        fig.add_trace(go.Scatter(
            x=q_df[pc_x],
            y=q_df[pc_y],
            mode="markers+text",
            name=f"{direction_label} (Light → Dark)",
            text=q_df["term_display"],
            textposition="top center",
            textfont=dict(size=11),
            marker=dict(
                size=marker_sizes,
                color=q_norm_mag,
                colorscale=colorscale_stops,
                cmin=0.0,
                cmax=1.0,
                line=dict(width=1, color="rgba(0,0,0,0.35)"),
                showscale=False,
            ),
            customdata=np.stack([q_df[size_col], q_df["mean_tfidf"]], axis=-1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{pc_x}: %{{x:.4f}}<br>"
                f"{pc_y}: %{{y:.4f}}<br>"
                f"{size_col}: %{{customdata[0]:.4f}}<br>"
                "mean_tfidf: %{customdata[1]:.4f}<extra></extra>"
            ),
        ))

    if sel_row is not None:
        tx_scaled = sel_row[pc_x] / sing_vals[ix]
        ty_scaled = sel_row[pc_y] / sing_vals[iy]
        fig.add_trace(go.Scatter(
            x=[tx_scaled], y=[ty_scaled], mode="markers+text",
            marker=dict(color="red", size=18, symbol="star", line=dict(width=1.5, color="black")),
            text=["SELECTED TWEET"], textposition="bottom center",
            name="Selected Tweet (Scaled Projection)",
            hovertext=f"Tweet: {sel_row['text']}<br>Translation: {translated_text}<br>Terms: {sel_row['top_tfidf_terms']}"
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Terms in Selected Tweet & Projected Tweet Position ({pc_x} vs {pc_y})",
        xaxis_title=f"{pc_x} ({var_ratio[ix]:.2%} var)",
        yaxis_title=f"{pc_y} ({var_ratio[iy]:.2%} var)",
        legend_title_text="Quadrant Direction Gradient",
    )
    st.plotly_chart(apply_pca_nav_layout(fig), use_container_width=True, config=PCA_PLOT_CONFIG)

with tab3:
    st.caption(
        "Drag to pan and scroll to zoom across every deduplicated Spanish tweet colored by source segment, "
        "alongside each segment's centroid (diamond markers) and the selected tweet (red star). "
        "Click any segment label or Avg centroid label in the legend to toggle it independently, or double-click a label to isolate it (double-click again to restore all)."
    )
    seg_means = (
        tweet_df.groupby(["segment", "family"], as_index=False)
        .agg(
            mean_x=(pc_x, "mean"),
            mean_y=(pc_y, "mean"),
            tweet_count=("tweet_id", "count"),
        )
        .set_index("segment")
    )

    ordered_tab3_segs = [s for s in SEGMENT_LABELS.values() if s in seg_means.index] + [
        s for s in seg_means.index if s not in SEGMENT_LABELS.values()
    ]

    fig2 = go.Figure()

    for seg_name in ordered_tab3_segs:
        seg_sub = tweet_df[tweet_df["segment"] == seg_name]
        srow = seg_means.loc[seg_name]
        seg_color = SEGMENT_COLORS.get(seg_name, "#111827")

        fig2.add_trace(go.Scatter(
            x=seg_sub[pc_x],
            y=seg_sub[pc_y],
            mode="markers",
            name=seg_name,
            marker=dict(color=seg_color, opacity=0.35),
            customdata=np.stack([seg_sub["text"], seg_sub["english_text"], seg_sub["top_tfidf_terms"]], axis=-1),
            hovertemplate=(
                f"<b>{seg_name}</b><br>"
                f"{pc_x}: %{{x:.4f}}<br>"
                f"{pc_y}: %{{y:.4f}}<br>"
                "text: %{customdata[0]}<br>"
                "english_text: %{customdata[1]}<br>"
                "top_tfidf_terms: %{customdata[2]}<extra></extra>"
            ),
        ))

        fig2.add_trace(go.Scatter(
            x=[srow["mean_x"]],
            y=[srow["mean_y"]],
            mode="markers+text",
            marker=dict(
                color=seg_color,
                size=16,
                symbol="diamond",
                line=dict(width=2, color="black"),
            ),
            text=[seg_name],
            textposition="top center",
            textfont=dict(size=12, color="white"),
            name=f"Avg: {seg_name}",
            hovertemplate=(
                f"<b>Avg: {seg_name}</b> ({srow['family']})<br>"
                f"Tweets (n): {srow['tweet_count']:,}<br>"
                f"Mean {pc_x}: {srow['mean_x']:.4f}<br>"
                f"Mean {pc_y}: {srow['mean_y']:.4f}<extra></extra>"
            ),
        ))

    if sel_row is not None:
        fig2.add_trace(go.Scatter(
            x=[sel_row[pc_x]], y=[sel_row[pc_y]], mode="markers+text",
            marker=dict(color="red", size=18, symbol="star", line=dict(width=1.5, color="black")),
            text=["SELECTED TWEET"], textposition="bottom center",
            name="Selected Tweet",
            hovertext=f"Tweet: {sel_row['text']}<br>Translation: {translated_text}<br>Terms: {sel_row['top_tfidf_terms']}"
        ))

    fig2.add_hline(y=0, line_dash="dash", line_color="gray")
    fig2.add_vline(x=0, line_dash="dash", line_color="gray")
    fig2 = apply_pca_nav_layout(fig2)
    fig2.update_layout(
        title=f"Tweet Projections & Segment Centroids ({pc_x} vs {pc_y})",
        xaxis_title=f"{pc_x} ({var_ratio[ix]:.2%} var)",
        yaxis_title=f"{pc_y} ({var_ratio[iy]:.2%} var)",
        legend_title_text="segment",
        legend=dict(
            font=dict(size=15),
            title=dict(font=dict(size=16)),
            itemsizing="constant",
        ),
    )
    st.plotly_chart(fig2, use_container_width=True, config=PCA_PLOT_CONFIG)

with tab4:
    st.caption(
        "Drag to rotate/orbit, right-drag (or Shift+drag) to pan, and scroll to zoom along the UMAP1, UMAP2, and UMAP3 axes. "
        "Click any legend label to toggle visibility or double-click to isolate a group."
    )
    col_info1, col_info2 = st.columns(2)
    col_info1.info(
        "**Agenda-Setters (Warm Tones):** News & Official Outlets + Verified Voices (≥2K)."
    )
    col_info2.info(
        "**Public Reaction (Cool Tones):** Independent Public, News Commentators, Direct News Replies & Comment-Section Debates."
    )

    view_mode = st.radio(
        "3D UMAP Lexical Clustering View",
        [
            "All 6 Voices (Grouped by Agenda-Setters vs. Public Reaction)",
            "Agenda-Setters vs. Public Reaction (2 Macro-Groups)",
            "Spotlight Single Voice Segment",
        ],
        horizontal=True,
    )

    fig3 = go.Figure()

    if view_mode == "All 6 Voices (Grouped by Agenda-Setters vs. Public Reaction)":
        ordered_legend = [SEGMENT_LEGEND_LABELS[s] for s in SEGMENT_LABELS.values()]
        legend_color_map = {
            SEGMENT_LEGEND_LABELS[seg]: SEGMENT_COLORS[seg]
            for seg in SEGMENT_LABELS.values()
        }
        fig3 = px.scatter_3d(
            tweet_df, x="UMAP1", y="UMAP2", z="UMAP3",
            color="segment_legend",
            color_discrete_map=legend_color_map,
            category_orders={"segment_legend": ordered_legend},
            hover_data=["family", "segment", "text", "english_text", "top_tfidf_terms"],
            opacity=0.72,
            labels={"segment_legend": "Group · Voice Segment"},
            title=f"3D UMAP (50 PCs): Vocabulary Clustering Across 6 Voices (n_neighbors={umap_neighbors}, min_dist={umap_min_dist})"
        )
        fig3.update_traces(marker=dict(size=4))

    elif view_mode == "Agenda-Setters vs. Public Reaction (2 Macro-Groups)":
        fig3 = px.scatter_3d(
            tweet_df, x="UMAP1", y="UMAP2", z="UMAP3",
            color="family", color_discrete_map=FAMILY_COLORS,
            hover_data=["segment", "text", "english_text", "top_tfidf_terms"],
            opacity=0.68,
            labels={"family": "Macro-Group"},
            title=f"3D UMAP (50 PCs): Agenda-Setters vs. Public Reaction (n_neighbors={umap_neighbors}, min_dist={umap_min_dist})"
        )
        fig3.update_traces(marker=dict(size=4))

    else:
        seg_counts = tweet_df["segment"].value_counts()
        ordered_segs = [s for s in SEGMENT_LABELS.values() if s in seg_counts.index] + [
            s for s in seg_counts.index if s not in SEGMENT_LABELS.values()
        ]
        target_seg = st.selectbox(
            "Select Voice Segment to Spotlight",
            ordered_segs,
            format_func=lambda s: f"{SEGMENT_LEGEND_LABELS.get(s, s)} · n={seg_counts[s]}"
        )
        bg_df = tweet_df[tweet_df["segment"] != target_seg]
        fg_df = tweet_df[tweet_df["segment"] == target_seg]
        spotlight_label = SEGMENT_LEGEND_LABELS.get(target_seg, target_seg)

        fig3.add_trace(go.Scatter3d(
            x=bg_df["UMAP1"], y=bg_df["UMAP2"], z=bg_df["UMAP3"],
            mode="markers",
            name="Other Voices (Background)",
            marker=dict(size=3, color="#D0D5DD", opacity=0.25),
            hoverinfo="skip",
        ))
        fig3.add_trace(go.Scatter3d(
            x=fg_df["UMAP1"], y=fg_df["UMAP2"], z=fg_df["UMAP3"],
            mode="markers",
            name=f"{spotlight_label} (n={len(fg_df)})",
            marker=dict(size=5, color=SEGMENT_COLORS.get(target_seg, "#2E5BBA"), opacity=0.88),
            customdata=np.stack([fg_df["family"], fg_df["segment"], fg_df["text"], fg_df["english_text"], fg_df["top_tfidf_terms"]], axis=-1),
            hovertemplate="<b>%{customdata[0]} · %{customdata[1]}</b><br>%{customdata[2]}<br><i>%{customdata[3]}</i><br>Terms: %{customdata[4]}<extra></extra>",
        ))
        fig3.update_layout(
            title=f"3D UMAP Spotlight: {spotlight_label} (n={len(fg_df)})",
        )

    if sel_row is not None:
        fig3.add_trace(go.Scatter3d(
            x=[sel_row["UMAP1"]], y=[sel_row["UMAP2"]], z=[sel_row["UMAP3"]],
            mode="markers+text",
            marker=dict(color="red", size=11, symbol="diamond", line=dict(width=2, color="black")),
            text=["SELECTED TWEET"], textposition="top center",
            name="Selected Tweet",
            hovertext=f"Tweet: {sel_row['text']}<br>Translation: {translated_text}<br>Terms: {sel_row['top_tfidf_terms']}"
        ))

    umap_plot_config = {
        "scrollZoom": True,
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToAdd": ["orbitRotation", "tableRotation", "pan3d", "zoom3d", "resetCameraDefault3d", "resetCameraLastSave3d"],
    }
    fig3.update_layout(
        height=720,
        margin=dict(l=0, r=0, b=0, t=45),
        dragmode="orbit",
        hovermode="closest",
        uirevision="umap_3d_scene",
        legend=dict(
            font=dict(size=15),
            title=dict(font=dict(size=16)),
            itemsizing="constant",
        ),
        scene=dict(
            dragmode="orbit",
            xaxis=dict(title="UMAP1", showspikes=True, spikesides=True, spikethickness=1),
            yaxis=dict(title="UMAP2", showspikes=True, spikesides=True, spikethickness=1),
            zaxis=dict(title="UMAP3", showspikes=True, spikesides=True, spikethickness=1),
        ),
    )
    st.plotly_chart(fig3, use_container_width=True, config=umap_plot_config)
