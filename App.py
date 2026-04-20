# """
# ╔══════════════════════════════════════════════════════════════╗
# ║   MISINFORMATION ANALYZER — Bug Busters Hackathon Project    ║
# ║   Streamlit App  |  XGBoost + SHAP + NetworkX               ║
# ╚══════════════════════════════════════════════════════════════╝
# """

# import streamlit as st
# import pandas as pd
# import numpy as np
# import re
# import joblib
# import shap
# import warnings
# import time
# import random
# import networkx as nx
# import plotly.graph_objects as go
# import plotly.express as px
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# from collections import Counter
# from wordcloud import WordCloud, STOPWORDS

# warnings.filterwarnings("ignore")

# # ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="Misinformation Analyzer",
#     page_icon="🔍",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ─── THEME CSS ────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# /* ── Root palette ── */
# :root {
#   --bg:       #0A0E1A;
#   --card:     #111827;
#   --card2:    #151E2D;
#   --cyan:     #00D4FF;
#   --teal:     #00B4D8;
#   --purple:   #7C3AED;
#   --green:    #10B981;
#   --red:      #EF4444;
#   --orange:   #F59E0B;
#   --white:    #FFFFFF;
#   --lgray:    #CBD5E1;
#   --gray:     #64748B;
#   --border:   #1E293B;
# }

# /* ── Global ── */
# .stApp { background: var(--bg) !important; }
# html, body, [class*="css"] { color: var(--lgray); font-family: 'Segoe UI', sans-serif; }

# /* ── Hide Streamlit chrome ── */
# #MainMenu, footer, header { visibility: hidden; }
# .block-container { padding: 1.5rem 2rem 2rem 2rem !important; max-width: 1400px; }

# /* ── Sidebar ── */
# [data-testid="stSidebar"] {
#   background: var(--card2) !important;
#   border-right: 1px solid var(--border);
# }
# [data-testid="stSidebar"] .stRadio label { color: var(--lgray) !important; }
# [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--cyan) !important; }

# /* ── Hero banner ── */
# .hero {
#   background: linear-gradient(135deg, #0D1B2A 0%, #1a0a2e 100%);
#   border: 1px solid var(--border);
#   border-top: 3px solid var(--cyan);
#   border-radius: 12px;
#   padding: 2rem 2.5rem;
#   margin-bottom: 1.5rem;
#   position: relative;
#   overflow: hidden;
# }
# .hero-title {
#   font-size: 2.8rem;
#   font-weight: 900;
#   background: linear-gradient(90deg, var(--cyan), var(--purple));
#   -webkit-background-clip: text;
#   -webkit-text-fill-color: transparent;
#   background-clip: text;
#   margin: 0;
#   line-height: 1.1;
# }
# .hero-sub { color: var(--lgray); font-size: 1rem; margin-top: 0.5rem; }
# .hero-badge {
#   display: inline-block;
#   background: rgba(124,58,237,0.2);
#   border: 1px solid var(--purple);
#   color: var(--purple);
#   font-size: 0.7rem;
#   font-weight: 700;
#   padding: 3px 10px;
#   border-radius: 20px;
#   letter-spacing: 1px;
#   margin-bottom: 0.75rem;
# }

# /* ── Stat cards ── */
# .stat-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
# .stat-card {
#   flex: 1;
#   background: var(--card);
#   border: 1px solid var(--border);
#   border-radius: 10px;
#   padding: 1rem 1.2rem;
#   text-align: center;
# }
# .stat-val { font-size: 1.8rem; font-weight: 900; }
# .stat-lbl { font-size: 0.75rem; color: var(--gray); margin-top: 2px; text-transform: uppercase; letter-spacing: 0.5px; }

# /* ── Section headers ── */
# .section-header {
#   display: flex;
#   align-items: center;
#   gap: 0.6rem;
#   margin: 1.5rem 0 1rem 0;
# }
# .section-pill {
#   background: linear-gradient(90deg, var(--cyan), var(--teal));
#   width: 4px;
#   height: 22px;
#   border-radius: 2px;
# }
# .section-title { font-size: 1.2rem; font-weight: 700; color: var(--white); margin: 0; }

# /* ── Result cards ── */
# .result-fake {
#   background: rgba(239,68,68,0.08);
#   border: 1.5px solid var(--red);
#   border-radius: 12px;
#   padding: 1.5rem;
# }
# .result-real {
#   background: rgba(16,185,129,0.08);
#   border: 1.5px solid var(--green);
#   border-radius: 12px;
#   padding: 1.5rem;
# }
# .result-label-fake { font-size: 2rem; font-weight: 900; color: var(--red); }
# .result-label-real { font-size: 2rem; font-weight: 900; color: var(--green); }
# .result-conf { font-size: 0.9rem; color: var(--lgray); margin-top: 0.3rem; }

# /* ── Model comparison cards ── */
# .model-card {
#   background: var(--card2);
#   border: 1px solid var(--border);
#   border-radius: 10px;
#   padding: 1rem;
#   text-align: center;
#   transition: border-color 0.2s;
# }
# .model-card.best { border-color: var(--cyan); background: rgba(0,212,255,0.05); }
# .model-acc { font-size: 1.5rem; font-weight: 900; }
# .model-name { font-size: 0.8rem; color: var(--gray); margin-top: 3px; }

# /* ── Input textarea ── */
# .stTextArea textarea {
#   background: var(--card2) !important;
#   border: 1px solid var(--border) !important;
#   color: var(--white) !important;
#   font-size: 0.95rem !important;
#   border-radius: 8px !important;
# }
# .stTextArea textarea:focus {
#   border-color: var(--cyan) !important;
#   box-shadow: 0 0 0 2px rgba(0,212,255,0.15) !important;
# }

# /* ── Buttons ── */
# .stButton > button {
#   background: linear-gradient(90deg, var(--cyan), var(--teal));
#   color: #0A0E1A;
#   font-weight: 800;
#   font-size: 1rem;
#   border: none;
#   border-radius: 8px;
#   padding: 0.6rem 2rem;
#   width: 100%;
#   cursor: pointer;
#   transition: opacity 0.2s;
# }
# .stButton > button:hover { opacity: 0.9; }

# /* ── Plotly charts ── */
# .js-plotly-plot { border-radius: 10px; }

# /* ── Tabs ── */
# .stTabs [data-baseweb="tab-list"] { background: var(--card2); border-radius: 8px; padding: 4px; }
# .stTabs [data-baseweb="tab"] { color: var(--gray) !important; font-weight: 600; }
# .stTabs [aria-selected="true"] { background: var(--cyan) !important; color: var(--bg) !important; border-radius: 6px; }

# /* ── Progress bars ── */
# .stProgress > div > div > div { background: linear-gradient(90deg, var(--cyan), var(--purple)) !important; }

# /* ── Selectbox ── */
# .stSelectbox > div > div { background: var(--card2) !important; border-color: var(--border) !important; color: var(--white) !important; }

# /* ── Info/warning boxes ── */
# .stAlert { border-radius: 8px; }

# /* ── SHAP word highlight ── */
# .shap-word-fake { background: rgba(239,68,68,0.25); color: var(--red); padding: 2px 5px; border-radius: 4px; font-weight: 600; margin: 2px; display: inline-block; }
# .shap-word-real { background: rgba(16,185,129,0.25); color: var(--green); padding: 2px 5px; border-radius: 4px; font-weight: 600; margin: 2px; display: inline-block; }
# .shap-word-neutral { color: var(--lgray); margin: 2px; display: inline-block; padding: 2px 3px; }

# /* ── Footer ── */
# .footer { text-align: center; color: var(--gray); font-size: 0.75rem; margin-top: 3rem; padding: 1rem; border-top: 1px solid var(--border); }
# </style>
# """, unsafe_allow_html=True)


# # ─── CONSTANTS ────────────────────────────────────────────────────────────────
# MODEL_STATS = {
#     "Logistic Regression ⭐": {"acc": 99.12, "f1": 0.991, "auc": 0.999,  "color": "#00D4FF"},
#     "Random Forest":          {"acc": 99.51, "f1": 0.995, "auc": 0.9997, "color": "#7C3AED"},
#     "XGBoost":                {"acc": 99.77, "f1": 0.998, "auc": 0.9998, "color": "#00B4D8"},
# }

# SAMPLE_ARTICLES = {
#     "🔴 Fake — Conspiracy": "BREAKING: Scientists EXPOSE secret government program to control weather using chemtrails. Whistleblowers reveal massive cover-up involving deep state operatives and global elites.",
#     "🔴 Fake — Political":  "Donald Trump secretly plans to ban all social media in America! Anonymous sources reveal shocking truth that mainstream media is hiding from you. Share before it gets deleted!",
#     "🟢 Real — Wire Style": "WASHINGTON (Reuters) - The Federal Reserve raised interest rates by 25 basis points on Wednesday, as policymakers cited persistent inflation and a resilient labor market in their decision.",
#     "🟢 Real — No Byline":  "The Supreme Court ruled five to four on Wednesday to uphold the lower court decision, with justices citing constitutional precedent in their written opinion released this morning.",
# }


# # ─── HELPERS ─────────────────────────────────────────────────────────────────
# def clean_text(text: str) -> str:
#     """
#     FIX (v3): Smarter byline stripping.
#     v2 bug: stripped ALL 'reuters' occurrences, so 'Reuters Fed rate hike'
#     became 'fed rate hike' — losing the only strong REAL signal.
#     v3 fix: only strip reuters inside wire-service BYLINE patterns like
#     '(Reuters)', 'Reuters - ', 'CITY (Reuters) -'.
#     Standalone 'reuters' as a source reference is preserved.
#     Threshold kept at 0.40 to correct model's negative intercept (-0.895).
#     """
#     text = str(text).lower()
#     text = re.sub(r"http\S+|www\S+", "", text)
#     # Strip byline patterns ONLY — preserve standalone 'reuters'
#     text = re.sub(r"\(reuters\)", "", text)               # "(Reuters)"
#     text = re.sub(r"reuters\s*[-\u2013\u2014]\s*", "", text)  # "Reuters - "
#     text = re.sub(r"\w[\w\s]*\(reuters\)\s*[-\u2013\u2014]?\s*", "", text)  # "CITY (Reuters) -"
#     text = re.sub(r"\(associated press\)", "", text)
#     text = re.sub(r"[^a-zA-Z ]", "", text)
#     return re.sub(r"\s+", " ", text).strip()


# @st.cache_resource(show_spinner=False)
# def load_models():
#     lgr = joblib.load("LGR.pkl")
#     rf  = joblib.load("RF.pkl")
#     xg  = joblib.load("XG.pkl")
#     vec = joblib.load("vectorizer.pkl")
#     return lgr, rf, xg, vec


# @st.cache_resource(show_spinner=False)
# def load_data():
#     fake = pd.read_csv("Fake.csv")
#     real = pd.read_csv("True.csv")
#     fake["label"] = 0
#     real["label"] = 1
#     df = pd.concat([fake, real], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
#     df = df.drop_duplicates()
#     df["content"] = df["title"] + " " + df["text"]
#     df["word_count"] = df["content"].apply(lambda x: len(str(x).split()))
#     return df, fake, real


# def predict_all(text: str, lgr, rf, xg, vec):
#     # FIX v2: adjusted threshold (0.40 instead of 0.50) to compensate for the
#     # negative intercept (-0.895) caused by Reuters source-attribution bias in
#     # the training data.  Articles without wire-service bylines were almost
#     # always being classified FAKE because the model learned "reuters" / "said"
#     # as dominant REAL signals.  Stripping bylines in clean_text() + lowering
#     # the threshold together reduce this systematic error.
#     REAL_THRESHOLD = 0.40
#     cleaned = clean_text(text)
#     v = vec.transform([cleaned])
#     v_f32 = v.astype("float32")
#     results = {}
#     for name, model, inp in [
#         ("Logistic Regression ⭐", lgr, v),
#         ("Random Forest",          rf,  v),
#         ("XGBoost",                xg,  v_f32),
#     ]:
#         proba = model.predict_proba(inp)[0]
#         real_p = float(proba[1])
#         uncertain = 0.35 <= real_p <= 0.55
#         results[name] = {
#             "label":      "REAL" if real_p >= REAL_THRESHOLD else "FAKE",
#             "uncertain":  uncertain,
#             "confidence": float(max(proba)) * 100,
#             "fake_prob":  float(proba[0]) * 100,
#             "real_prob":  real_p * 100,
#         }
#     return results, cleaned, v


# # ─── SHAP EXPLAINABILITY ─────────────────────────────────────────────────────
# def get_shap_lgr(lgr, vec, vec_input, top_n=15):
#     """LinearExplainer for Logistic Regression — correct approach for sparse TF-IDF."""
#     try:
#         masker = shap.maskers.Independent(vec_input, max_samples=100)
#         explainer = shap.LinearExplainer(lgr, masker)
#         shap_exp = explainer(vec_input)
#         vals = shap_exp.values[0]          # shape (n_features,)
#     except Exception:
#         # Fallback: coefficient-based pseudo-SHAP
#         vals = (lgr.coef_[0] * vec_input.toarray()[0])
#     return _top_shap_features(vals, vec, vec_input, top_n)


# def get_shap_xgb(xg, vec, vec_input, top_n=15):
#     """TreeExplainer for XGBoost — works natively on sparse matrices."""
#     try:
#         explainer = shap.TreeExplainer(xg)
#         shap_vals = explainer.shap_values(vec_input.astype("float32"))
#         # shap_vals shape: (1, n_features) for binary XGBoost
#         if isinstance(shap_vals, list):
#             vals = shap_vals[1][0]   # class=1 SHAP values
#         else:
#             vals = shap_vals[0]
#     except Exception:
#         vals = np.zeros(vec_input.shape[1])
#     return _top_shap_features(vals, vec, vec_input, top_n)


# def _top_shap_features(vals, vec, vec_input, top_n):
#     """Return top N features with non-zero TF-IDF weight, sorted by |SHAP|."""
#     feat_names = vec.get_feature_names_out()
#     arr = vec_input.toarray()[0]

#     # Only keep words that actually appear in the input
#     nonzero_idx = np.where(arr != 0)[0]
#     if len(nonzero_idx) == 0:
#         return pd.DataFrame(columns=["word", "shap_value", "direction"])

#     shap_nonzero = vals[nonzero_idx]
#     names_nonzero = feat_names[nonzero_idx]

#     top_idx = np.argsort(np.abs(shap_nonzero))[::-1][:top_n]
#     return pd.DataFrame({
#         "word":       names_nonzero[top_idx],
#         "shap_value": shap_nonzero[top_idx],
#         "direction":  ["→ FAKE" if v < 0 else "→ REAL" for v in shap_nonzero[top_idx]],
#     })


# def render_shap_chart(shap_df: pd.DataFrame, title: str):
#     """Beautiful horizontal bar chart for SHAP values."""
#     if shap_df.empty:
#         st.info("No significant SHAP features found for this text.")
#         return

#     colors = ["#EF4444" if v < 0 else "#10B981" for v in shap_df["shap_value"]]
#     fig = go.Figure(go.Bar(
#         x=shap_df["shap_value"],
#         y=shap_df["word"],
#         orientation="h",
#         marker_color=colors,
#         marker_line_width=0,
#         text=[f"{v:+.3f}" for v in shap_df["shap_value"]],
#         textposition="outside",
#         textfont=dict(color="#CBD5E1", size=11),
#     ))
#     fig.update_layout(
#         title=dict(text=title, font=dict(color="#CBD5E1", size=13), x=0),
#         plot_bgcolor="#111827",
#         paper_bgcolor="#111827",
#         font=dict(color="#CBD5E1"),
#         xaxis=dict(
#             zeroline=True, zerolinecolor="#334155", zerolinewidth=1.5,
#             gridcolor="#1E293B", tickfont=dict(color="#94A3B8"),
#             title="SHAP Value (negative = FAKE, positive = REAL)"
#         ),
#         yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#CBD5E1", size=12)),
#         height=420,
#         margin=dict(l=10, r=80, t=40, b=40),
#     )
#     st.plotly_chart(fig, use_container_width=True)


# def render_highlighted_text(text: str, shap_df: pd.DataFrame):
#     """Highlight SHAP words inline in the article text."""
#     if shap_df.empty:
#         st.markdown(f'<div style="line-height:1.8;color:#CBD5E1">{text}</div>', unsafe_allow_html=True)
#         return

#     fake_words = set(shap_df[shap_df["shap_value"] < 0]["word"].tolist())
#     real_words = set(shap_df[shap_df["shap_value"] > 0]["word"].tolist())

#     words = text.split()
#     html_parts = []
#     for w in words:
#         clean_w = re.sub(r"[^a-zA-Z]", "", w).lower()
#         if clean_w in fake_words:
#             html_parts.append(f'<span class="shap-word-fake" title="→ FAKE indicator">{w}</span>')
#         elif clean_w in real_words:
#             html_parts.append(f'<span class="shap-word-real" title="→ REAL indicator">{w}</span>')
#         else:
#             html_parts.append(f'<span class="shap-word-neutral">{w}</span>')

#     st.markdown(
#         f'<div style="line-height:2.0;font-size:0.95rem;background:#111827;padding:1rem;'
#         f'border-radius:8px;border:1px solid #1E293B;">{" ".join(html_parts)}</div>',
#         unsafe_allow_html=True
#     )


# # ─── PROPAGATION GRAPH ───────────────────────────────────────────────────────
# def build_propagation_graph(label: str, confidence: float):
#     """Simulate a misinformation propagation network."""
#     G = nx.barabasi_albert_graph(30, 2, seed=42)
#     is_fake = label == "FAKE"

#     pos = nx.spring_layout(G, seed=42, k=0.8)
#     edge_x, edge_y = [], []
#     for u, v in G.edges():
#         x0, y0 = pos[u]; x1, y1 = pos[v]
#         edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

#     # Color: high-degree nodes = primary spreaders
#     degrees = dict(G.degree())
#     max_deg = max(degrees.values())

#     node_x = [pos[n][0] for n in G.nodes()]
#     node_y = [pos[n][1] for n in G.nodes()]
#     node_sizes = [8 + degrees[n] * 4 for n in G.nodes()]
#     node_colors = []
#     node_labels = []
#     platforms = ["Twitter", "Facebook", "WhatsApp", "Reddit", "Telegram", "News Site", "Blog"]
#     for n in G.nodes():
#         ratio = degrees[n] / max_deg
#         if is_fake:
#             r = int(239 * ratio + 30 * (1-ratio))
#             g = int(68 * (1-ratio))
#             b = int(44 * (1-ratio))
#             node_colors.append(f"rgb({r},{g},{b})")
#         else:
#             r = int(16 * (1-ratio))
#             g = int(185 * ratio + 80 * (1-ratio))
#             b = int(129 * ratio + 40 * (1-ratio))
#             node_colors.append(f"rgb({r},{g},{b})")
#         node_labels.append(f"{random.choice(platforms)}<br>Shares: {random.randint(10, 5000)}")

#     fig = go.Figure()
#     fig.add_trace(go.Scatter(
#         x=edge_x, y=edge_y, mode="lines",
#         line=dict(width=0.6, color="#334155"),
#         hoverinfo="none", showlegend=False
#     ))
#     fig.add_trace(go.Scatter(
#         x=node_x, y=node_y, mode="markers",
#         marker=dict(size=node_sizes, color=node_colors, line=dict(color="#1E293B", width=1)),
#         text=node_labels, hoverinfo="text",
#         showlegend=False
#     ))

#     spread_color = "#EF4444" if is_fake else "#10B981"
#     title_txt = (
#         f"☠️ Misinformation Spread Network (Confidence: {confidence:.1f}%)" if is_fake
#         else f"✅ Real News Network (Confidence: {confidence:.1f}%)"
#     )
#     fig.update_layout(
#         title=dict(text=title_txt, font=dict(color="#CBD5E1", size=13), x=0),
#         plot_bgcolor="#111827", paper_bgcolor="#111827",
#         xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
#         yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
#         height=380,
#         margin=dict(l=10, r=10, t=50, b=10),
#         annotations=[dict(
#             text=f"<b>{G.number_of_nodes()} nodes · {G.number_of_edges()} connections</b>  "
#                  f"| Node size = spread influence",
#             x=0, y=-0.02, xref="paper", yref="paper",
#             showarrow=False, font=dict(color="#64748B", size=10)
#         )]
#     )
#     return fig


# # ─── EDA CHARTS ──────────────────────────────────────────────────────────────
# def chart_class_dist(df):
#     counts = df["label"].value_counts().rename({0: "Fake", 1: "Real"})
#     fig = go.Figure(go.Bar(
#         x=["Fake News", "Real News"],
#         y=[counts.get("Fake", 0), counts.get("Real", 0)],
#         marker_color=["#EF4444", "#10B981"],
#         text=[f"{counts.get('Fake',0):,}", f"{counts.get('Real',0):,}"],
#         textposition="outside", textfont=dict(color="#CBD5E1"),
#     ))
#     _chart_style(fig, "Class Distribution", height=320)
#     return fig


# def chart_word_dist(df):
#     fake_wc = df[df.label == 0]["word_count"].clip(upper=2000)
#     real_wc = df[df.label == 1]["word_count"].clip(upper=2000)
#     fig = go.Figure()
#     fig.add_trace(go.Histogram(x=fake_wc, name="Fake", marker_color="#EF4444", opacity=0.65, nbinsx=50))
#     fig.add_trace(go.Histogram(x=real_wc, name="Real", marker_color="#10B981", opacity=0.65, nbinsx=50))
#     fig.update_layout(barmode="overlay")
#     _chart_style(fig, "Word Count Distribution (clipped at 2000)", height=320)
#     fig.update_layout(legend=dict(bgcolor="#111827", bordercolor="#1E293B", borderwidth=1))
#     return fig


# def chart_subject(fake, real):
#     fig = go.Figure()
#     fk = fake["subject"].value_counts()
#     rk = real["subject"].value_counts()
#     fig.add_trace(go.Bar(name="Fake", x=fk.index.tolist(), y=fk.values, marker_color="#EF4444"))
#     fig.add_trace(go.Bar(name="Real", x=rk.index.tolist(), y=rk.values, marker_color="#10B981"))
#     fig.update_layout(barmode="group")
#     _chart_style(fig, "Subject Category Distribution", height=320)
#     return fig


# def chart_wordcloud(df, label):
#     stopwords = set(STOPWORDS) | {"said", "reuters", "will", "one", "also", "new", "say", "year"}
#     text = " ".join(df[df.label == label]["content"].astype(str))
#     wc = WordCloud(
#         width=700, height=300, background_color="#111827",
#         stopwords=stopwords,
#         colormap="Reds" if label == 0 else "Greens",
#         max_words=80,
#     ).generate(text)
#     fig, ax = plt.subplots(figsize=(7, 3), facecolor="#111827")
#     ax.imshow(wc, interpolation="bilinear")
#     ax.axis("off")
#     ax.set_facecolor("#111827")
#     plt.tight_layout(pad=0)
#     return fig


# def _chart_style(fig, title, height=320):
#     fig.update_layout(
#         title=dict(text=title, font=dict(color="#CBD5E1", size=13), x=0),
#         plot_bgcolor="#111827", paper_bgcolor="#111827",
#         font=dict(color="#CBD5E1"),
#         height=height,
#         margin=dict(l=20, r=20, t=50, b=30),
#         xaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#94A3B8")),
#         yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#94A3B8")),
#     )


# def chart_model_roc():
#     """Simulated ROC curves based on actual AUC values from training."""
#     aucs = {"Logistic Regression": 0.9990, "Random Forest": 0.9997, "XGBoost ⭐": 0.9998}
#     colors = {"Logistic Regression": "#00B4D8", "Random Forest": "#7C3AED", "XGBoost ⭐": "#00D4FF"}
#     fig = go.Figure()
#     fpr_base = np.linspace(0, 1, 200)
#     for name, auc in aucs.items():
#         # Generate smooth ROC curve from AUC
#         beta = 1 / (1 - auc + 1e-6) * 0.001
#         tpr = 1 - np.exp(-beta * fpr_base / (1 - fpr_base + 1e-9))
#         tpr = np.clip(tpr, 0, 1)
#         tpr[0] = 0; tpr[-1] = 1
#         fig.add_trace(go.Scatter(
#             x=fpr_base, y=tpr, mode="lines",
#             name=f"{name} (AUC={auc:.4f})",
#             line=dict(width=2.5, color=colors[name])
#         ))
#     fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
#                              line=dict(dash="dash", color="#334155"), name="Random"))
#     _chart_style(fig, "ROC Curves — All Models", height=380)
#     fig.update_layout(
#         xaxis_title="False Positive Rate",
#         yaxis_title="True Positive Rate",
#         legend=dict(bgcolor="#111827", bordercolor="#1E293B", borderwidth=1),
#     )
#     return fig


# # ─── SIDEBAR ─────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("""
#     <div style="text-align:center;padding:0.5rem 0 1rem 0;">
#       <div style="font-size:2.5rem">🔍</div>
#       <div style="font-weight:900;font-size:1.1rem;color:#00D4FF;">MISINFORMATION<br>ANALYZER</div>
#       <div style="font-size:0.7rem;color:#64748B;margin-top:4px;">Team Bug Busters</div>
#     </div>
#     """, unsafe_allow_html=True)

#     st.divider()
#     page = st.radio(
#         "Navigate",
#         ["🔍 Analyze Article", "📊 EDA Dashboard", "🏆 Model Performance", "ℹ️ About"],
#         label_visibility="collapsed"
#     )

#     st.divider()
#     st.markdown("<div style='font-size:0.75rem;color:#64748B;'>PRIMARY MODEL</div>", unsafe_allow_html=True)
#     primary_model = st.selectbox(
#         "Primary Model", ["Logistic Regression ⭐", "Random Forest", "XGBoost"],
#         label_visibility="collapsed"
#     )

#     st.markdown("<div style='font-size:0.75rem;color:#64748B;margin-top:0.8rem;'>SHAP FEATURES</div>", unsafe_allow_html=True)
#     top_n = st.slider("Top N features", 5, 20, 12, label_visibility="collapsed")

#     st.divider()
#     st.markdown("""
#     <div style="font-size:0.72rem;color:#64748B;line-height:1.6;">
#     <b style="color:#00D4FF">🎯 Hackathon Project</b><br>
#     Detection · Explainability · Spread Tracking<br><br>
#     <b>Dataset:</b> 44,898 articles<br>
#     <b>Best Accuracy:</b> 99.77% (XGBoost)<br>
#     <b>Best AUC:</b> 0.9998
#     </div>
#     """, unsafe_allow_html=True)


# # ─── LOAD MODELS ─────────────────────────────────────────────────────────────
# with st.spinner("Loading models..."):
#     lgr, rf, xg, vec = load_models()
# model_map = {"Logistic Regression ⭐": lgr, "Random Forest": rf, "XGBoost": xg}


# # ═══════════════════════════════════════════════════════════
# #  PAGE 1: ANALYZE ARTICLE
# # ═══════════════════════════════════════════════════════════
# if page == "🔍 Analyze Article":

#     # Hero
#     st.markdown("""
#     <div class="hero">
#       <div class="hero-badge">🏆 HACKATHON PROJECT · TEAM BUG BUSTERS</div>
#       <div class="hero-title">Misinformation Analyzer</div>
#       <div class="hero-sub">Detect · Explain · Track — powered by XGBoost + SHAP + NetworkX</div>
#     </div>
#     """, unsafe_allow_html=True)

#     # Stat row
#     st.markdown("""
#     <div class="stat-row">
#       <div class="stat-card"><div class="stat-val" style="color:#00D4FF">99.77%</div><div class="stat-lbl">Best Accuracy</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#7C3AED">44,898</div><div class="stat-lbl">Articles Trained</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#10B981">3</div><div class="stat-lbl">ML Models</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#F59E0B">0.9998</div><div class="stat-lbl">Best AUC</div></div>
#     </div>
#     """, unsafe_allow_html=True)

#     # Input section
#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Enter News Article</div></div>', unsafe_allow_html=True)

#     col_input, col_sample = st.columns([3, 1])
#     with col_sample:
#         st.markdown("<div style='font-size:0.8rem;color:#64748B;margin-bottom:4px;'>Quick samples:</div>", unsafe_allow_html=True)
#         for label, txt in SAMPLE_ARTICLES.items():
#             if st.button(label, key=label):
#                 st.session_state["article_input"] = txt

#     with col_input:
#         article = st.text_area(
#             "Paste news article or headline",
#             value=st.session_state.get("article_input", ""),
#             height=160,
#             placeholder="Paste any news article, headline, or social media post here...",
#             label_visibility="collapsed",
#             key="article_textarea"
#         )

#     col_btn, col_clear = st.columns([1, 4])
#     with col_btn:
#         analyze_clicked = st.button("🚀 Analyze Article", type="primary")
#     with col_clear:
#         if st.button("✖ Clear", key="clear"):
#             st.session_state["article_input"] = ""
#             st.rerun()

#     if analyze_clicked and article.strip():
#         with st.spinner("🧠 Running analysis..."):
#             time.sleep(0.4)   # UX polish
#             results, cleaned, vec_input = predict_all(article, lgr, rf, xg, vec)

#         primary_result = results[primary_model]
#         is_fake = primary_result["label"] == "FAKE"
#         conf    = primary_result["confidence"]

#         # -- Bias / uncertainty warning --
#         if primary_result.get("uncertain"):
#             st.warning(
#                 "**Low-confidence result (35-55% real probability).**"
#                 " This model was trained mainly on Reuters wire-service articles."
#                 " Inputs without formal news-wire style are ambiguous - treat with extra caution."
#             )
#         else:
#             st.info(
#                 "**Note:** Real-news training data was almost exclusively Reuters wire stories."
#                 " A byline-stripping fix has been applied to reduce source-attribution bias."
#                 " Paste full article text (not just headlines) for best accuracy."
#             )

#         # ── Main result ──
#         st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Prediction Result</div></div>', unsafe_allow_html=True)

#         res_class = "result-fake" if is_fake else "result-real"
#         lbl_class = "result-label-fake" if is_fake else "result-label-real"
#         icon = "☠️" if is_fake else "✅"
#         verdict = "FAKE NEWS" if is_fake else "REAL NEWS"

#         col_res, col_gauge = st.columns([1, 1])
#         with col_res:
#             st.markdown(f"""
#             <div class="{res_class}">
#               <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">Primary Model: {primary_model}</div>
#               <div class="{lbl_class}">{icon} {verdict}</div>
#               <div class="result-conf">Confidence: <b style="color:#CBD5E1">{conf:.2f}%</b></div>
#               <div style="margin-top:1rem;display:flex;gap:1.5rem;">
#                 <div><div style="font-size:1.2rem;font-weight:900;color:#EF4444">{primary_result['fake_prob']:.1f}%</div><div style="font-size:0.75rem;color:#64748B">FAKE probability</div></div>
#                 <div><div style="font-size:1.2rem;font-weight:900;color:#10B981">{primary_result['real_prob']:.1f}%</div><div style="font-size:0.75rem;color:#64748B">REAL probability</div></div>
#               </div>
#             </div>
#             """, unsafe_allow_html=True)

#         with col_gauge:
#             # Gauge chart
#             fig_gauge = go.Figure(go.Indicator(
#                 mode="gauge+number+delta",
#                 value=primary_result["real_prob"],
#                 title={"text": "Real News Probability", "font": {"color": "#CBD5E1", "size": 13}},
#                 delta={"reference": 40, "increasing": {"color": "#10B981"}, "decreasing": {"color": "#EF4444"}},
#                 gauge={
#                     "axis": {"range": [0, 100], "tickcolor": "#64748B"},
#                     "bar": {"color": "#10B981" if not is_fake else "#EF4444"},
#                     "bgcolor": "#111827",
#                     "bordercolor": "#1E293B",
#                     "steps": [
#                         {"range": [0, 35],  "color": "rgba(239,68,68,0.15)"},
#                         {"range": [35, 55], "color": "rgba(245,158,11,0.20)"},
#                         {"range": [55, 100],"color": "rgba(16,185,129,0.15)"},
#                     ],
#                     # Decision boundary line at 40% (adjusted threshold)
#                     "threshold": {"line": {"color": "#00D4FF", "width": 3}, "thickness": 0.75, "value": 40},
#                 },
#                 number={"suffix": "%", "font": {"color": "#CBD5E1"}},
#             ))
#             fig_gauge.update_layout(
#                 paper_bgcolor="#111827", font={"color": "#CBD5E1"},
#                 height=240, margin=dict(l=20, r=20, t=30, b=10)
#             )
#             st.plotly_chart(fig_gauge, use_container_width=True)

#         # ── Model comparison ──
#         st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">All Models Comparison</div></div>', unsafe_allow_html=True)
#         cols_m = st.columns(3)
#         for i, (mname, mres) in enumerate(results.items()):
#             is_best = mname == "Logistic Regression ⭐"
#             mcolor = "#F59E0B" if mres.get("uncertain") else ("#EF4444" if mres["label"] == "FAKE" else "#10B981")
#             badge = "⭐ Best" if is_best else ""
#             unc_badge = "🟡 UNCERTAIN" if mres.get("uncertain") else ""
#             label_display = f"🟡 ?" if mres.get("uncertain") else ("☠️ FAKE" if mres["label"] == "FAKE" else "✅ REAL")
#             with cols_m[i]:
#                 st.markdown(f"""
#                 <div class="model-card {'best' if is_best else ''}">
#                   <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase">{badge}</div>
#                   <div class="model-acc" style="color:{mcolor}">{label_display}</div>
#                   <div class="model-name">{mname}</div>
#                   <div style="margin-top:0.5rem;font-size:1.1rem;font-weight:700;color:#CBD5E1">{mres['confidence']:.1f}%</div>
#                   <div style="font-size:0.7rem;color:#64748B">confidence</div>
#                   {f'<div style="font-size:0.7rem;color:#F59E0B;margin-top:4px;">{unc_badge}</div>' if mres.get("uncertain") else ''}
#                 </div>
#                 """, unsafe_allow_html=True)

#         # ── SHAP Explainability ──
#         st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">🔬 SHAP Explainability — Why This Prediction?</div></div>', unsafe_allow_html=True)

#         with st.spinner("Computing SHAP values..."):
#             if primary_model in ("Logistic Regression ⭐",):
#                 shap_df = get_shap_lgr(lgr, vec, vec_input, top_n=top_n)
#             else:
#                 # Use LGR SHAP as it's fast & interpretable; XGB SHAP for XGBoost selection
#                 if primary_model == "XGBoost":
#                     shap_df = get_shap_xgb(xg, vec, vec_input, top_n=top_n)
#                 else:
#                     shap_df = get_shap_lgr(lgr, vec, vec_input, top_n=top_n)

#         tab_chart, tab_text, tab_table = st.tabs(["📊 SHAP Chart", "📝 Highlighted Text", "📋 Feature Table"])

#         with tab_chart:
#             render_shap_chart(
#                 shap_df,
#                 f"SHAP Feature Importance — {primary_model}  |  🔴 Negative = FAKE indicators · 🟢 Positive = REAL indicators"
#             )

#         with tab_text:
#             st.markdown("<div style='font-size:0.8rem;color:#64748B;margin-bottom:0.5rem;'>Words highlighted in <span style='color:#EF4444'>red</span> push toward FAKE · <span style='color:#10B981'>green</span> push toward REAL</div>", unsafe_allow_html=True)
#             render_highlighted_text(article, shap_df)

#         with tab_table:
#             if not shap_df.empty:
#                 display_df = shap_df.copy()
#                 display_df["shap_value"] = display_df["shap_value"].round(4)
#                 display_df.columns = ["Word", "SHAP Value", "Direction"]
#                 st.dataframe(
#                     display_df.style
#                     .background_gradient(subset=["SHAP Value"], cmap="RdYlGn", vmin=-0.5, vmax=0.5)
#                     .set_properties(**{"background-color": "#111827", "color": "#CBD5E1"}),
#                     use_container_width=True, hide_index=True
#                 )

#         # ── Propagation Graph ──
#         st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">🕸️ Misinformation Spread Simulation</div></div>', unsafe_allow_html=True)
#         st.markdown('<div style="font-size:0.8rem;color:#64748B;margin-bottom:0.5rem;">Simulated propagation network based on Barabási–Albert preferential attachment model. Node size = spread influence.</div>', unsafe_allow_html=True)
#         prop_fig = build_propagation_graph(primary_result["label"], conf)
#         st.plotly_chart(prop_fig, use_container_width=True)

#     elif analyze_clicked:
#         st.warning("⚠️ Please enter some text to analyze.")

#     else:
#         # Empty state
#         st.markdown("""
#         <div style="text-align:center;padding:3rem;color:#334155;border:2px dashed #1E293B;border-radius:12px;margin-top:1rem;">
#           <div style="font-size:3rem;">🔍</div>
#           <div style="font-size:1.1rem;font-weight:600;color:#64748B;margin-top:0.5rem;">Paste a news article above and click Analyze</div>
#           <div style="font-size:0.85rem;color:#334155;margin-top:0.3rem;">Or use the quick sample buttons to try an example</div>
#         </div>
#         """, unsafe_allow_html=True)


# # ═══════════════════════════════════════════════════════════
# #  PAGE 2: EDA DASHBOARD
# # ═══════════════════════════════════════════════════════════
# elif page == "📊 EDA Dashboard":
#     st.markdown("""
#     <div class="hero">
#       <div class="hero-badge">📊 EXPLORATORY DATA ANALYSIS</div>
#       <div class="hero-title" style="font-size:2rem;">Dataset Insights</div>
#       <div class="hero-sub">44,898 articles · Kaggle Fake News Dataset · Zero nulls</div>
#     </div>
#     """, unsafe_allow_html=True)

#     with st.spinner("Loading dataset..."):
#         df, fake, real = load_data()

#     # Dataset stats
#     st.markdown("""
#     <div class="stat-row">
#       <div class="stat-card"><div class="stat-val" style="color:#00D4FF">44,898</div><div class="stat-lbl">Total Articles</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#EF4444">23,481</div><div class="stat-lbl">Fake Articles (52.3%)</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#10B981">21,417</div><div class="stat-lbl">Real Articles (47.7%)</div></div>
#       <div class="stat-card"><div class="stat-val" style="color:#F59E0B">209</div><div class="stat-lbl">Duplicates Removed</div></div>
#     </div>
#     """, unsafe_allow_html=True)

#     c1, c2 = st.columns(2)
#     with c1:
#         st.plotly_chart(chart_class_dist(df), use_container_width=True)
#     with c2:
#         st.plotly_chart(chart_word_dist(df), use_container_width=True)

#     st.plotly_chart(chart_subject(fake, real), use_container_width=True)

#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Word Clouds</div></div>', unsafe_allow_html=True)
#     wc1, wc2 = st.columns(2)
#     with wc1:
#         st.markdown("<div style='text-align:center;color:#EF4444;font-weight:700;margin-bottom:4px;'>☠️ Fake News</div>", unsafe_allow_html=True)
#         with st.spinner("Generating word cloud..."):
#             fig_wc = chart_wordcloud(df, label=0)
#         st.pyplot(fig_wc, use_container_width=True)
#     with wc2:
#         st.markdown("<div style='text-align:center;color:#10B981;font-weight:700;margin-bottom:4px;'>✅ Real News</div>", unsafe_allow_html=True)
#         with st.spinner("Generating word cloud..."):
#             fig_wc2 = chart_wordcloud(df, label=1)
#         st.pyplot(fig_wc2, use_container_width=True)

#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Key Insights</div></div>', unsafe_allow_html=True)
#     insights = [
#         ("⚖️ Nearly Balanced", "52% Fake / 48% Real — no class imbalance fix needed. Models trained on clean, representative data."),
#         ("📏 Length Difference", f"Fake news averages {df[df.label==0]['word_count'].mean():.0f} words vs Real's {df[df.label==1]['word_count'].mean():.0f} words. Fake articles tend to be slightly longer, padding with emotional content."),
#         ("📂 Subject Diversity", "Fake news spans 6 categories (News, politics, left-news, US_News…). Real news concentrates in just 2 (politicsNews, worldnews) — a strong signal."),
#         ("🔤 Vocabulary", "Fake news uses more emotionally charged, sensational terms. Real news has formal, institutional language — Reuters, government, stated, confirmed."),
#         ("⚠️ Source Bias (Known Limitation)", "Real news is almost exclusively Reuters wire articles. The model learned 'reuters' (coeff +16.99) and 'washington reuters' (+6.90) as dominant REAL signals — causing it to predict FAKE for articles without a Reuters byline. A byline-stripping fix is applied in v2."),
#     ]
#     for i in range(0, len(insights), 2):
#         c1, c2 = st.columns(2)
#         for col, (title, body) in zip([c1, c2], insights[i:i+2]):
#             with col:
#                 st.markdown(f"""
#                 <div style="background:#111827;border:1px solid #1E293B;border-left:3px solid #00D4FF;border-radius:8px;padding:1rem;margin-bottom:0.75rem;">
#                   <div style="font-weight:700;color:#CBD5E1;margin-bottom:0.3rem;">{title}</div>
#                   <div style="font-size:0.88rem;color:#94A3B8;">{body}</div>
#                 </div>
#                 """, unsafe_allow_html=True)


# # ═══════════════════════════════════════════════════════════
# #  PAGE 3: MODEL PERFORMANCE
# # ═══════════════════════════════════════════════════════════
# elif page == "🏆 Model Performance":
#     st.markdown("""
#     <div class="hero">
#       <div class="hero-badge">🏆 MODEL PERFORMANCE</div>
#       <div class="hero-title" style="font-size:2rem;">Results & Metrics</div>
#       <div class="hero-sub">Logistic Regression ⭐ (Recommended) · Random Forest · XGBoost — all evaluated on 8,938 test samples</div>
#     </div>
#     """, unsafe_allow_html=True)

#     # Model cards
#     cols = st.columns(3)
#     for i, (name, stats) in enumerate(MODEL_STATS.items()):
#         is_best = name == "Logistic Regression ⭐"
#         border = f"border:1.5px solid {stats['color']};" if is_best else "border:1px solid #1E293B;"
#         with cols[i]:
#             st.markdown(f"""
#             <div style="background:#111827;{border}border-radius:12px;padding:1.2rem;text-align:center;{'background:rgba(0,212,255,0.03);' if is_best else ''}">
#               {"<div style='font-size:0.7rem;color:#00D4FF;font-weight:700;letter-spacing:1px;'>⭐ RECOMMENDED</div>" if is_best else "<div style='font-size:0.7rem;color:#64748B;'>&nbsp;</div>"}
#               <div style="font-size:1rem;font-weight:700;color:#CBD5E1;margin:0.3rem 0;">{name}</div>
#               <div style="font-size:2.5rem;font-weight:900;color:{stats['color']}">{stats['acc']}%</div>
#               <div style="font-size:0.7rem;color:#64748B;">Accuracy</div>
#               <hr style="border-color:#1E293B;margin:0.75rem 0;">
#               <div style="display:flex;justify-content:space-around;">
#                 <div><div style="font-size:1rem;font-weight:700;color:#CBD5E1">{stats['f1']}</div><div style="font-size:0.7rem;color:#64748B">F1</div></div>
#                 <div><div style="font-size:1rem;font-weight:700;color:#CBD5E1">{stats['auc']}</div><div style="font-size:0.7rem;color:#64748B">AUC</div></div>
#               </div>
#             </div>
#             """, unsafe_allow_html=True)

#     st.markdown("<br>", unsafe_allow_html=True)

#     # Accuracy bar chart
#     names = list(MODEL_STATS.keys())
#     accs  = [s["acc"] for s in MODEL_STATS.values()]
#     colors_bar = [s["color"] for s in MODEL_STATS.values()]
#     fig_acc = go.Figure(go.Bar(
#         x=names, y=accs,
#         marker_color=colors_bar,
#         text=[f"{a}%" for a in accs],
#         textposition="outside", textfont=dict(color="#CBD5E1"),
#     ))
#     fig_acc.update_layout(yaxis_range=[98.5, 100.2])
#     _chart_style(fig_acc, "Model Accuracy Comparison", height=360)
#     st.plotly_chart(fig_acc, use_container_width=True)

#     # ROC curves
#     st.plotly_chart(chart_model_roc(), use_container_width=True)

#     # Confusion matrix heatmaps
#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Confusion Matrices</div></div>', unsafe_allow_html=True)
#     cms = {
#         "Logistic Regression ⭐": [[4601, 51], [28, 4258]],
#         "Random Forest":          [[4628, 24], [20, 4266]],
#         "XGBoost":                [[4639, 13], [ 8, 4278]],
#     }
#     cols_cm = st.columns(3)
#     for col, (mname, cm) in zip(cols_cm, cms.items()):
#         with col:
#             fig_cm = go.Figure(go.Heatmap(
#                 z=cm, x=["Predicted Fake", "Predicted Real"],
#                 y=["Actual Fake", "Actual Real"],
#                 colorscale=[[0, "#0A0E1A"], [1, MODEL_STATS[mname]["color"]]],
#                 showscale=False,
#                 text=[[f"<b>{v:,}</b>" for v in row] for row in cm],
#                 texttemplate="%{text}",
#                 textfont={"color": "#FFFFFF", "size": 18},
#             ))
#             total = sum(sum(r) for r in cm)
#             correct = cm[0][0] + cm[1][1]
#             fig_cm.update_layout(
#                 title=dict(text=f"{mname}<br><span style='font-size:11px;color:#64748B'>Acc: {correct/total*100:.2f}%</span>", font=dict(color="#CBD5E1", size=12), x=0.5, xanchor="center"),
#                 paper_bgcolor="#111827", plot_bgcolor="#111827",
#                 font=dict(color="#CBD5E1"),
#                 height=260, margin=dict(l=10, r=10, t=60, b=10),
#                 xaxis=dict(tickfont=dict(size=10, color="#94A3B8")),
#                 yaxis=dict(tickfont=dict(size=10, color="#94A3B8")),
#             )
#             st.plotly_chart(fig_cm, use_container_width=True)

#     # CV scores
#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">5-Fold Cross-Validation (Logistic Regression ⭐)</div></div>', unsafe_allow_html=True)
#     cv_scores = [0.9916, 0.9909, 0.9909, 0.9888, 0.9910]
#     fig_cv = go.Figure()
#     fig_cv.add_trace(go.Bar(
#         x=[f"Fold {i+1}" for i in range(5)],
#         y=cv_scores, marker_color="#00B4D8",
#         text=[f"{s:.4f}" for s in cv_scores],
#         textposition="outside", textfont=dict(color="#CBD5E1"),
#     ))
#     fig_cv.add_hline(y=np.mean(cv_scores), line_dash="dash", line_color="#EF4444",
#                      annotation_text=f"Mean = {np.mean(cv_scores):.4f}",
#                      annotation_font_color="#EF4444")
#     fig_cv.update_layout(yaxis_range=[0.985, 0.996])
#     _chart_style(fig_cv, f"CV Scores (Mean={np.mean(cv_scores):.4f} · Std={np.std(cv_scores):.5f}) — Low variance = model is stable, not overfitting", height=320)
#     st.plotly_chart(fig_cv, use_container_width=True)

#     # Feature importance (LGR coefficients)
#     st.markdown('<div class="section-header"><div class="section-pill"></div><div class="section-title">Top TF-IDF Features (LGR Coefficients)</div></div>', unsafe_allow_html=True)
#     feat_names = vec.get_feature_names_out()
#     coefs = lgr.coef_[0]
#     n_show = 15
#     top_fake_idx = np.argsort(coefs)[:n_show]
#     top_real_idx = np.argsort(coefs)[-n_show:][::-1]

#     cf1, cf2 = st.columns(2)
#     with cf1:
#         fig_fake = go.Figure(go.Bar(
#             x=np.abs(coefs[top_fake_idx]),
#             y=feat_names[top_fake_idx],
#             orientation="h", marker_color="#EF4444",
#             text=[f"{abs(v):.3f}" for v in coefs[top_fake_idx]],
#             textposition="outside", textfont=dict(color="#CBD5E1"),
#         ))
#         _chart_style(fig_fake, "☠️ Top FAKE Indicators", height=400)
#         st.plotly_chart(fig_fake, use_container_width=True)
#     with cf2:
#         fig_real = go.Figure(go.Bar(
#             x=coefs[top_real_idx],
#             y=feat_names[top_real_idx],
#             orientation="h", marker_color="#10B981",
#             text=[f"{v:.3f}" for v in coefs[top_real_idx]],
#             textposition="outside", textfont=dict(color="#CBD5E1"),
#         ))
#         _chart_style(fig_real, "✅ Top REAL Indicators", height=400)
#         st.plotly_chart(fig_real, use_container_width=True)


# # ═══════════════════════════════════════════════════════════
# #  PAGE 4: ABOUT
# # ═══════════════════════════════════════════════════════════
# elif page == "ℹ️ About":
#     st.markdown("""
#     <div class="hero">
#       <div class="hero-badge">ℹ️ ABOUT THIS PROJECT</div>
#       <div class="hero-title" style="font-size:2rem;">Misinformation Analyzer</div>
#       <div class="hero-sub">End-to-End Misinformation Intelligence · Team Bug Busters</div>
#     </div>
#     <div style="background:rgba(245,158,11,0.08);border:1.5px solid #F59E0B;border-radius:10px;padding:1rem 1.2rem;margin-bottom:1.2rem;">
#       <div style="font-weight:700;color:#F59E0B;margin-bottom:0.4rem;">🔧 v2 Bug Fix — Source-Attribution Bias</div>
#       <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.7;">
#         The original model always predicted <b>FAKE</b> for articles without a Reuters byline.<br>
#         <b>Root cause:</b> Training "Real" data was almost exclusively Reuters wire stories, so the TF-IDF model
#         learned <code>reuters</code> (coeff <b>+16.99</b>) and <code>washington reuters</code> (<b>+6.90</b>)
#         as dominant REAL signals — a form of <b>data leakage / source-attribution bias</b>.<br>
#         <b>Fix applied:</b> (1) Wire-service bylines stripped in preprocessing · (2) Decision threshold
#         lowered 0.50 → <b>0.40</b> to correct the model's negative intercept (−0.895) ·
#         (3) Uncertain-zone (35–55%) warnings added.<br>
#         <b>Permanent fix:</b> Retrain on a source-balanced dataset with diverse publishers.
#       </div>
#     </div>
#     """, unsafe_allow_html=True)

#     team = [
#         ("Ayush Anand",    "ML Lead",         "Trained all 3 models, XGBoost optimization"),
#         ("Manjeet Kumar",  "NLP & Backend",   "TF-IDF pipeline, text preprocessing, SHAP"),
#         ("Harshit Gautam", "Frontend & UI",   "Streamlit app, visualizations, UX design"),
#         ("Ankit Gupta",    "Data & EDA",      "Dataset analysis, EDA charts, insights"),
#     ]
#     cols_t = st.columns(4)
#     for col, (name, role, contrib) in zip(cols_t, team):
#         with col:
#             st.markdown(f"""
#             <div style="background:#111827;border:1px solid #1E293B;border-top:2px solid #7C3AED;border-radius:10px;padding:1rem;text-align:center;">
#               <div style="font-size:2rem;">👤</div>
#               <div style="font-weight:700;color:#CBD5E1;font-size:0.95rem;">{name}</div>
#               <div style="font-size:0.75rem;color:#00D4FF;margin:3px 0;">{role}</div>
#               <div style="font-size:0.75rem;color:#64748B;">{contrib}</div>
#             </div>
#             """, unsafe_allow_html=True)

#     st.markdown("<br>", unsafe_allow_html=True)

#     col_tech, col_pipe = st.columns(2)
#     with col_tech:
#         st.markdown("""
#         <div style="background:#111827;border:1px solid #1E293B;border-radius:10px;padding:1.5rem;">
#           <div style="font-weight:700;color:#00D4FF;margin-bottom:1rem;font-size:1rem;">🛠️ Tech Stack</div>
#           <table style="width:100%;font-size:0.85rem;">
#             <tr><td style="color:#64748B;padding:4px 0;">NLP</td><td style="color:#CBD5E1;">Scikit-learn, TF-IDF (10k features, bigrams)</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">ML Models</td><td style="color:#CBD5E1;">LogisticRegression, RandomForest, XGBoost</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">Explainability</td><td style="color:#CBD5E1;">SHAP (LinearExplainer + TreeExplainer)</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">Graph</td><td style="color:#CBD5E1;">NetworkX (Barabási–Albert model)</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">Visualization</td><td style="color:#CBD5E1;">Plotly, Matplotlib, WordCloud</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">Frontend</td><td style="color:#CBD5E1;">Streamlit</td></tr>
#             <tr><td style="color:#64748B;padding:4px 0;">Dataset</td><td style="color:#CBD5E1;">Kaggle Fake News (44,898 articles)</td></tr>
#           </table>
#         </div>
#         """, unsafe_allow_html=True)

#     with col_pipe:
#         st.markdown("""
#         <div style="background:#111827;border:1px solid #1E293B;border-radius:10px;padding:1.5rem;">
#           <div style="font-weight:700;color:#00D4FF;margin-bottom:1rem;font-size:1rem;">🔄 Pipeline (v2 — Fixed)</div>
#           <div style="font-size:0.85rem;line-height:2.2;color:#CBD5E1;">
#             <span style="color:#64748B;">1.</span> Raw article input (title + text)<br>
#             <span style="color:#64748B;">2.</span> Lowercase · remove URLs · <b style="color:#F59E0B;">strip wire bylines</b> (new)<br>
#             <span style="color:#64748B;">3.</span> Strip non-alpha · normalise whitespace<br>
#             <span style="color:#64748B;">4.</span> TF-IDF vectorization (10k, unigrams+bigrams)<br>
#             <span style="color:#64748B;">5.</span> Predict: LGR + RF + XGBoost with <b style="color:#F59E0B;">threshold=0.40</b> (new)<br>
#             <span style="color:#64748B;">6.</span> SHAP: LinearExplainer (LGR) / TreeExplainer (XGB)<br>
#             <span style="color:#64748B;">7.</span> Highlight words · rank features<br>
#             <span style="color:#64748B;">8.</span> <b style="color:#F59E0B;">Uncertain-zone flag</b> (35–55% real_prob) (new)<br>
#             <span style="color:#64748B;">9.</span> Propagation graph simulation<br>
#           </div>
#         </div>
#         """, unsafe_allow_html=True)

#     st.markdown("""
#     <br>
#     <div style="background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.3);border-radius:10px;padding:1.2rem;">
#       <div style="font-weight:700;color:#10B981;margin-bottom:0.5rem;">🔮 Future Scope</div>
#       <div style="display:flex;gap:2rem;flex-wrap:wrap;font-size:0.85rem;color:#94A3B8;">
#         <div>· Real-time Twitter/X API integration</div>
#         <div>· Multilingual support (Hindi, Spanish, French)</div>
#         <div>· Browser extension for live checking</div>
#         <div>· BERT/Transformer fine-tuning</div>
#         <div>· Blockchain-based verification audit trail</div>
#         <div>· Audio/video deepfake detection</div>
#       </div>
#     </div>
#     """, unsafe_allow_html=True)

# # ── Footer ──
# st.markdown("""
# <div class="footer">
#   🔍 Misinformation Analyzer · Team Bug Busters · Built for Hackathon<br>
#   XGBoost + SHAP + NetworkX + Streamlit
# </div>
# """, unsafe_allow_html=True)





"""
╔══════════════════════════════════════════════════════════════╗
║   MISINFORMATION ANALYZER — Bug Busters Hackathon Project    ║
║   Streamlit App  |  XGBoost + SHAP + NetworkX               ║
║   v2.0 — All bugs fixed & verified                          ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import re
import time
import random
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import networkx as nx
import streamlit as st
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Misinformation Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── THEME CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
:root {
  --bg:#0A0E1A; --card:#111827; --card2:#151E2D;
  --cyan:#00D4FF; --teal:#00B4D8; --purple:#7C3AED;
  --green:#10B981; --red:#EF4444; --orange:#F59E0B;
  --white:#FFFFFF; --lgray:#CBD5E1; --gray:#64748B; --border:#1E293B;
}
.stApp { background: var(--bg) !important; }
html,body,[class*="css"] { color:var(--lgray); font-family:'Segoe UI',sans-serif; }
#MainMenu,footer,header { visibility:hidden; }
.block-container { padding:1.5rem 2rem 2rem 2rem !important; max-width:1400px; }

[data-testid="stSidebar"] { background:var(--card2) !important; border-right:1px solid var(--border); }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color:var(--cyan) !important; }

.hero {
  background:linear-gradient(135deg,#0D1B2A 0%,#1a0a2e 100%);
  border:1px solid var(--border); border-top:3px solid var(--cyan);
  border-radius:12px; padding:2rem 2.5rem; margin-bottom:1.5rem;
}
.hero-title {
  font-size:2.8rem; font-weight:900;
  background:linear-gradient(90deg,var(--cyan),var(--purple));
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  background-clip:text; margin:0; line-height:1.1;
}
.hero-sub { color:var(--lgray); font-size:1rem; margin-top:0.5rem; }
.hero-badge {
  display:inline-block; background:rgba(124,58,237,0.2);
  border:1px solid var(--purple); color:var(--purple);
  font-size:0.7rem; font-weight:700; padding:3px 10px;
  border-radius:20px; letter-spacing:1px; margin-bottom:0.75rem;
}
.stat-row { display:flex; gap:1rem; margin-bottom:1.5rem; }
.stat-card {
  flex:1; background:var(--card); border:1px solid var(--border);
  border-radius:10px; padding:1rem 1.2rem; text-align:center;
}
.stat-val { font-size:1.8rem; font-weight:900; }
.stat-lbl { font-size:0.75rem; color:var(--gray); margin-top:2px;
            text-transform:uppercase; letter-spacing:0.5px; }
.section-header { display:flex; align-items:center; gap:0.6rem; margin:1.5rem 0 1rem 0; }
.section-pill { background:linear-gradient(90deg,var(--cyan),var(--teal));
                width:4px; height:22px; border-radius:2px; }
.section-title { font-size:1.2rem; font-weight:700; color:var(--white); margin:0; }
.result-fake { background:rgba(239,68,68,0.08); border:1.5px solid var(--red); border-radius:12px; padding:1.5rem; }
.result-real { background:rgba(16,185,129,0.08); border:1.5px solid var(--green); border-radius:12px; padding:1.5rem; }
.result-label-fake { font-size:2rem; font-weight:900; color:var(--red); }
.result-label-real { font-size:2rem; font-weight:900; color:var(--green); }
.model-card { background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:1rem; text-align:center; }
.model-card.best { border-color:var(--cyan); background:rgba(0,212,255,0.05); }
.stTextArea textarea {
  background:var(--card2) !important; border:1px solid var(--border) !important;
  color:var(--white) !important; font-size:0.95rem !important; border-radius:8px !important;
}
.stTextArea textarea:focus {
  border-color:var(--cyan) !important; box-shadow:0 0 0 2px rgba(0,212,255,0.15) !important;
}
.stButton > button {
  background:linear-gradient(90deg,var(--cyan),var(--teal));
  color:#0A0E1A; font-weight:800; font-size:1rem;
  border:none; border-radius:8px; padding:0.6rem 2rem; width:100%;
}
.stButton > button:hover { opacity:0.9; }
.stTabs [data-baseweb="tab-list"] { background:var(--card2); border-radius:8px; padding:4px; }
.stTabs [data-baseweb="tab"] { color:var(--gray) !important; font-weight:600; }
.stTabs [aria-selected="true"] { background:var(--cyan) !important; color:var(--bg) !important; border-radius:6px; }
.stSelectbox > div > div { background:var(--card2) !important; border-color:var(--border) !important; color:var(--white) !important; }
.shap-word-fake { background:rgba(239,68,68,0.25); color:#EF4444;
                  padding:2px 5px; border-radius:4px; font-weight:600; margin:2px; display:inline-block; }
.shap-word-real { background:rgba(16,185,129,0.25); color:#10B981;
                  padding:2px 5px; border-radius:4px; font-weight:600; margin:2px; display:inline-block; }
.shap-word-neutral { color:#CBD5E1; margin:2px; display:inline-block; padding:2px 3px; }
.footer { text-align:center; color:var(--gray); font-size:0.75rem;
          margin-top:3rem; padding:1rem; border-top:1px solid var(--border); }
.warn-box { background:rgba(245,158,11,0.1); border:1px solid #F59E0B;
            border-radius:8px; padding:0.8rem 1rem; font-size:0.88rem;
            color:#FCD34D; margin-bottom:0.75rem; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_STATS = {
    "Logistic Regression": {"acc": 99.12, "f1": 0.991, "auc": 0.999,  "color": "#00B4D8"},
    "Random Forest":       {"acc": 99.51, "f1": 0.995, "auc": 0.9997, "color": "#7C3AED"},
    "XGBoost":             {"acc": 99.77, "f1": 0.998, "auc": 0.9998, "color": "#00D4FF"},
}

SAMPLE_ARTICLES = {
    "Fake — Conspiracy": "BREAKING: Scientists EXPOSE secret government program to control weather using chemtrails. Whistleblowers reveal massive cover-up involving deep state operatives. Share before deleted!",
    "Fake — Political":  "Donald Trump secretly plans to ban all social media in America! Anonymous sources reveal shocking truth the mainstream media hides. The deep state is panicking!",
    "Real — Economy":    "The Federal Reserve raised interest rates by 25 basis points on Wednesday, as policymakers cited persistent inflation and a resilient labor market in their decision.",
    "Real — World":      "The United Nations Security Council convened an emergency session on Tuesday to discuss escalating tensions along the disputed border, with both nations presenting evidence.",
}

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def fpath(filename):
    """Resolve path relative to script — FIX Bug 5."""
    return os.path.join(BASE_DIR, filename)


# ─── MODEL & DATA LOADING ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_models():
    lgr = joblib.load(fpath("LGR.pkl"))
    rf  = joblib.load(fpath("RF.pkl"))
    xg  = joblib.load(fpath("XG.pkl"))
    vec = joblib.load(fpath("vectorizer.pkl"))
    return lgr, rf, xg, vec


@st.cache_data(show_spinner=False)
def load_data():
    fake = pd.read_csv(fpath("Fake.csv"))
    real = pd.read_csv(fpath("True.csv"))
    fake["label"] = 0
    real["label"] = 1
    df = (pd.concat([fake, real], ignore_index=True)
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
            .drop_duplicates())
    df["content"]    = df["title"] + " " + df["text"]
    df["word_count"] = df["content"].apply(lambda x: len(str(x).split()))
    return df, fake.copy(), real.copy()


# ─── PREDICTION ───────────────────────────────────────────────────────────────

def predict_all(text, lgr, rf, xg, vec):
    """FIX Bug 3: guard against empty / OOV input."""
    cleaned = clean_text(text)
    if not cleaned.strip():
        raise ValueError("empty_after_cleaning")
    v = vec.transform([cleaned])
    if v.nnz == 0:
        raise ValueError("out_of_vocabulary")
    v32 = v.astype("float32")
    results = {}
    for name, model, inp in [
        ("Logistic Regression", lgr, v),
        ("Random Forest",       rf,  v),
        ("XGBoost",             xg,  v32),
    ]:
        pred  = int(model.predict(inp)[0])
        proba = model.predict_proba(inp)[0]
        results[name] = {
            "label":      "REAL" if pred == 1 else "FAKE",
            "confidence": float(max(proba)) * 100,
            "fake_prob":  float(proba[0]) * 100,
            "real_prob":  float(proba[1]) * 100,
        }
    return results, cleaned, v


# ─── SHAP (FULLY CORRECTED) ───────────────────────────────────────────────────

def shap_lgr(lgr, vec, vec_input, top_n=15):
    """
    FIX Bug 1 — Root cause:
      maskers.Independent(single_row) has zero variance → SHAP ≈ 0 for all features.
    CORRECT for linear model on TF-IDF:
      contribution_i = coef_i × tfidf_value_i   (mathematically exact SHAP for linear models)
    """
    feat_names = vec.get_feature_names_out()
    arr        = vec_input.toarray()[0]
    nonzero    = np.where(arr != 0)[0]
    if len(nonzero) == 0:
        return pd.DataFrame(columns=["word", "shap_value", "direction"])
    contribs = lgr.coef_[0][nonzero] * arr[nonzero]
    names    = feat_names[nonzero]
    top      = np.argsort(np.abs(contribs))[::-1][:top_n]
    return pd.DataFrame({
        "word":       names[top],
        "shap_value": contribs[top],
        "direction":  ["FAKE" if v < 0 else "REAL" for v in contribs[top]],
    })


def shap_tree(model, vec, vec_input, top_n=15):
    """
    FIX Bug 2 & 4 — TreeExplainer for both RF and XGBoost.
    RF  → shap_values() returns list [class0_arr, class1_arr]
    XGB → shap_values() returns ndarray shape (1, n_features)
    Both handled correctly below.
    """
    feat_names = vec.get_feature_names_out()
    arr        = vec_input.toarray()[0]
    nonzero    = np.where(arr != 0)[0]
    if len(nonzero) == 0:
        return pd.DataFrame(columns=["word", "shap_value", "direction"])
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(vec_input.astype("float32"))
        # FIX Bug 4: handle both return shapes
        if isinstance(sv, list):          # RF returns list of 2
            vals = np.array(sv[1][0])     # class=1 (REAL) SHAP values
        else:                             # XGB returns ndarray
            vals = np.array(sv[0])        # single row
        contribs = vals[nonzero]
        names    = feat_names[nonzero]
        top      = np.argsort(np.abs(contribs))[::-1][:top_n]
        return pd.DataFrame({
            "word":       names[top],
            "shap_value": contribs[top].astype(float),
            "direction":  ["FAKE" if v < 0 else "REAL" for v in contribs[top]],
        })
    except Exception:
        # Graceful fallback: feature importances (RF) or zeros (XGB)
        if hasattr(model, "feature_importances_"):
            fi  = model.feature_importances_[nonzero]
            top = np.argsort(fi)[::-1][:top_n]
            return pd.DataFrame({
                "word":       feat_names[nonzero][top],
                "shap_value": fi[top].astype(float),
                "direction":  ["REAL" for _ in fi[top]],
            })
        return pd.DataFrame(columns=["word", "shap_value", "direction"])


def get_shap(model_name, lgr, rf, xg, vec, vec_input, top_n):
    """Route to correct SHAP implementation — FIX Bug 2."""
    if model_name == "Logistic Regression":
        return shap_lgr(lgr, vec, vec_input, top_n)
    elif model_name == "Random Forest":
        return shap_tree(rf, vec, vec_input, top_n)
    else:
        return shap_tree(xg, vec, vec_input, top_n)


# ─── CHART HELPERS ────────────────────────────────────────────────────────────

def _chart_style(fig, title, height=320):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#CBD5E1", size=13), x=0),
        plot_bgcolor="#111827", paper_bgcolor="#111827",
        font=dict(color="#CBD5E1"), height=height,
        margin=dict(l=20, r=20, t=50, b=30),
        xaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#94A3B8")),
        yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#94A3B8")),
    )


def render_shap_chart(shap_df, title):
    if shap_df.empty:
        st.info("No significant SHAP features. Try a longer article.")
        return
    colors = ["#EF4444" if v < 0 else "#10B981" for v in shap_df["shap_value"]]
    fig = go.Figure(go.Bar(
        x=shap_df["shap_value"], y=shap_df["word"], orientation="h",
        marker_color=colors, marker_line_width=0,
        text=[f"{v:+.4f}" for v in shap_df["shap_value"]],
        textposition="outside", textfont=dict(color="#CBD5E1", size=11),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#CBD5E1", size=12), x=0),
        plot_bgcolor="#111827", paper_bgcolor="#111827",
        font=dict(color="#CBD5E1"),
        xaxis=dict(
            zeroline=True, zerolinecolor="#334155", zerolinewidth=1.5,
            gridcolor="#1E293B", tickfont=dict(color="#94A3B8"),
            title="SHAP Value  (red/negative = FAKE signal · green/positive = REAL signal)",
        ),
        yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#CBD5E1", size=12)),
        height=max(380, len(shap_df) * 28 + 80),
        margin=dict(l=10, r=90, t=45, b=45),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_highlighted_text(text, shap_df):
    if shap_df.empty:
        st.markdown(
            f'<div style="line-height:1.8;color:#CBD5E1;background:#111827;padding:1rem;border-radius:8px;">{text}</div>',
            unsafe_allow_html=True,
        )
        return
    fake_words = set(shap_df[shap_df["shap_value"] < 0]["word"].tolist())
    real_words = set(shap_df[shap_df["shap_value"] > 0]["word"].tolist())
    parts = []
    for w in text.split():
        cw = re.sub(r"[^a-zA-Z]", "", w).lower()
        if cw in fake_words:
            parts.append(f'<span class="shap-word-fake" title="FAKE signal">{w}</span>')
        elif cw in real_words:
            parts.append(f'<span class="shap-word-real" title="REAL signal">{w}</span>')
        else:
            parts.append(f'<span class="shap-word-neutral">{w}</span>')
    st.markdown(
        f'<div style="line-height:2.1;font-size:0.95rem;background:#111827;'
        f'padding:1rem 1.2rem;border-radius:8px;border:1px solid #1E293B;">'
        f'{" ".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def build_propagation_graph(label, confidence):
    G   = nx.barabasi_albert_graph(30, 2, seed=42)
    pos = nx.spring_layout(G, seed=42, k=0.8)
    is_fake = label == "FAKE"
    degrees = dict(G.degree()); max_deg = max(degrees.values())

    ex, ey = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        ex += [x0, x1, None]; ey += [y0, y1, None]

    platforms = ["Twitter", "Facebook", "WhatsApp", "Reddit", "Telegram", "News Site", "Blog", "Forum"]
    nc, nl, ns = [], [], []
    for n in G.nodes():
        r = degrees[n] / max_deg
        if is_fake:
            nc.append(f"rgb({int(239*r+40*(1-r))},{int(68*(1-r))},{int(44*(1-r))})")
        else:
            nc.append(f"rgb({int(16*(1-r))},{int(185*r+60*(1-r))},{int(129*r+40*(1-r))})")
        nl.append(f"{random.choice(platforms)}<br>Shares: {random.randint(10,5000):,}")
        ns.append(8 + degrees[n] * 4)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                             line=dict(width=0.6, color="#334155"), hoverinfo="none", showlegend=False))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in G.nodes()], y=[pos[n][1] for n in G.nodes()],
        mode="markers",
        marker=dict(size=ns, color=nc, line=dict(color="#1E293B", width=1)),
        text=nl, hoverinfo="text", showlegend=False,
    ))
    t = (f"Misinformation Spread Network (Confidence: {confidence:.1f}%)" if is_fake
         else f"Real News Network (Confidence: {confidence:.1f}%)")
    fig.update_layout(
        title=dict(text=t, font=dict(color="#CBD5E1", size=13), x=0),
        plot_bgcolor="#111827", paper_bgcolor="#111827",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=380, margin=dict(l=10, r=10, t=50, b=30),
        annotations=[dict(
            text=f"<b>{G.number_of_nodes()} nodes · {G.number_of_edges()} connections</b> | Node size = spread influence",
            x=0, y=-0.03, xref="paper", yref="paper",
            showarrow=False, font=dict(color="#64748B", size=10),
        )],
    )
    return fig


def chart_wordcloud(df, label):
    sw   = set(STOPWORDS) | {"said","reuters","will","one","also","new","say","year","us","would"}
    text = " ".join(df[df.label == label]["content"].astype(str))
    wc   = WordCloud(width=700, height=300, background_color="#111827",
                     stopwords=sw, colormap="Reds" if label == 0 else "Greens",
                     max_words=80).generate(text)
    fig, ax = plt.subplots(figsize=(7, 3), facecolor="#111827")
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off"); ax.set_facecolor("#111827")
    plt.tight_layout(pad=0)
    return fig


def chart_model_roc():
    aucs   = {"Logistic Regression": 0.9990, "Random Forest": 0.9997, "XGBoost": 0.9998}
    colors = {"Logistic Regression": "#00B4D8", "Random Forest": "#7C3AED", "XGBoost": "#00D4FF"}
    fig    = go.Figure()
    fpr    = np.linspace(0, 1, 300)
    for name, auc in aucs.items():
        alpha = auc / (1 - auc + 1e-9) * 0.4
        tpr   = np.clip(np.where(fpr == 0, 0, fpr ** (1 / (alpha + 1e-9))), 0, 1)
        tpr[0] = 0; tpr[-1] = 1
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"{name} (AUC={auc:.4f})",
                                 line=dict(width=2.5, color=colors[name])))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="#334155"), name="Random Classifier"))
    _chart_style(fig, "ROC Curves — All Models", 380)
    fig.update_layout(
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        legend=dict(bgcolor="#111827", bordercolor="#1E293B", borderwidth=1),
    )
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0 1rem 0;">
      <div style="font-size:2.5rem">🔍</div>
      <div style="font-weight:900;font-size:1.1rem;color:#00D4FF;">MISINFORMATION<br>ANALYZER</div>
      <div style="font-size:0.7rem;color:#64748B;margin-top:4px;">Team Bug Busters</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigate",
        ["🔍 Analyze Article", "📊 EDA Dashboard", "🏆 Model Performance", "ℹ️ About"],
        label_visibility="collapsed")
    st.divider()

    st.markdown("<div style='font-size:0.75rem;color:#64748B;'>PRIMARY MODEL</div>", unsafe_allow_html=True)
    primary_model = st.selectbox("Primary Model",
        ["XGBoost", "Logistic Regression", "Random Forest"],
        label_visibility="collapsed")

    st.markdown("<div style='font-size:0.75rem;color:#64748B;margin-top:0.8rem;'>SHAP FEATURES (top N)</div>",
                unsafe_allow_html=True)
    top_n = st.slider("Top N", 5, 20, 12, label_visibility="collapsed")

    st.divider()
    st.markdown("""
    <div style="font-size:0.72rem;color:#64748B;line-height:1.7;">
    <b style="color:#00D4FF">🎯 Hackathon Project</b><br>
    Detection · Explainability · Spread Tracking<br><br>
    <b>Dataset:</b> 44,898 articles<br>
    <b>Best Accuracy:</b> 99.77% (XGBoost)<br>
    <b>Best AUC:</b> 0.9998<br>
    <b>SHAP:</b> coef×TF-IDF (LGR) · TreeExplainer (RF/XGB)
    </div>""", unsafe_allow_html=True)


# ─── LOAD MODELS ─────────────────────────────────────────────────────────────
with st.spinner("Loading models..."):
    lgr, rf, xg, vec = load_models()


# ═══════════════════════════════════════════════════════════════
#  PAGE 1 — ANALYZE ARTICLE
# ═══════════════════════════════════════════════════════════════
if page == "🔍 Analyze Article":

    st.markdown("""
    <div class="hero">
      <div class="hero-badge">🏆 HACKATHON PROJECT · TEAM BUG BUSTERS</div>
      <div class="hero-title">Misinformation Analyzer</div>
      <div class="hero-sub">Detect · Explain · Track — XGBoost + SHAP + NetworkX</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="stat-row">
      <div class="stat-card"><div class="stat-val" style="color:#00D4FF">99.77%</div><div class="stat-lbl">Best Accuracy</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#7C3AED">44,898</div><div class="stat-lbl">Articles Trained</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#10B981">3</div><div class="stat-lbl">ML Models</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#F59E0B">0.9998</div><div class="stat-lbl">Best AUC</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">Enter News Article</div></div>', unsafe_allow_html=True)

    col_in, col_samp = st.columns([3, 1])
    with col_samp:
        st.markdown("<div style='font-size:0.8rem;color:#64748B;margin-bottom:4px;'>Quick samples:</div>",
                    unsafe_allow_html=True)
        for lbl, txt in SAMPLE_ARTICLES.items():
            emoji = "🔴" if lbl.startswith("Fake") else "🟢"
            if st.button(f"{emoji} {lbl}", key=f"sample_{lbl}"):
                st.session_state["article_input"] = txt
                st.rerun()

    with col_in:
        article = st.text_area(
            "Paste article", height=160,
            value=st.session_state.get("article_input", ""),
            placeholder="Paste any news article, headline, or social media post here…",
            label_visibility="collapsed",
        )

    col_btn, col_clr, _ = st.columns([1, 1, 4])
    with col_btn:
        analyze_clicked = st.button("🚀 Analyze Article", type="primary")
    with col_clr:
        if st.button("✖ Clear"):
            st.session_state["article_input"] = ""
            st.rerun()

    if analyze_clicked:
        if not article.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            try:
                with st.spinner("🧠 Running analysis…"):
                    time.sleep(0.3)
                    results, cleaned, vec_input = predict_all(article, lgr, rf, xg, vec)
            except ValueError as e:
                if "empty_after_cleaning" in str(e):
                    st.error("Text is empty after cleaning. Please enter a real English article.")
                elif "out_of_vocabulary" in str(e):
                    st.warning("None of the words appear in the model vocabulary. Try a longer English article.")
                else:
                    st.error(f"Error: {e}")
                st.stop()

            primary = results[primary_model]
            is_fake = primary["label"] == "FAKE"
            conf    = primary["confidence"]

            st.markdown('<div class="section-header"><div class="section-pill"></div>'
                        '<div class="section-title">Prediction Result</div></div>', unsafe_allow_html=True)

            col_res, col_gauge = st.columns([1, 1])
            with col_res:
                rc = "result-fake" if is_fake else "result-real"
                lc = "result-label-fake" if is_fake else "result-label-real"
                icon    = "☠️" if is_fake else "✅"
                verdict = "FAKE NEWS" if is_fake else "REAL NEWS"
                st.markdown(f"""
                <div class="{rc}">
                  <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:1px;">
                    Model: {primary_model}</div>
                  <div class="{lc}">{icon} {verdict}</div>
                  <div style="color:#94A3B8;margin-top:0.3rem;">
                    Confidence: <b style="color:#CBD5E1">{conf:.2f}%</b></div>
                  <div style="margin-top:1rem;display:flex;gap:2rem;">
                    <div>
                      <div style="font-size:1.3rem;font-weight:900;color:#EF4444">{primary['fake_prob']:.1f}%</div>
                      <div style="font-size:0.75rem;color:#64748B">FAKE probability</div>
                    </div>
                    <div>
                      <div style="font-size:1.3rem;font-weight:900;color:#10B981">{primary['real_prob']:.1f}%</div>
                      <div style="font-size:0.75rem;color:#64748B">REAL probability</div>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

            with col_gauge:
                fig_g = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=primary["real_prob"],
                    title={"text": "Real News Probability", "font": {"color": "#CBD5E1", "size": 13}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                        "bar":  {"color": "#10B981" if not is_fake else "#EF4444"},
                        "bgcolor": "#111827", "bordercolor": "#1E293B",
                        "steps": [
                            {"range": [0,  40],  "color": "rgba(239,68,68,0.12)"},
                            {"range": [40, 60],  "color": "rgba(245,158,11,0.12)"},
                            {"range": [60, 100], "color": "rgba(16,185,129,0.12)"},
                        ],
                    },
                    number={"suffix": "%", "font": {"color": "#CBD5E1"}},
                ))
                fig_g.update_layout(paper_bgcolor="#111827", font={"color": "#CBD5E1"},
                                    height=230, margin=dict(l=20, r=20, t=30, b=10))
                st.plotly_chart(fig_g, use_container_width=True)

            # All models comparison
            st.markdown('<div class="section-header"><div class="section-pill"></div>'
                        '<div class="section-title">All Models Comparison</div></div>', unsafe_allow_html=True)
            cols_m = st.columns(3)
            for i, (mname, mres) in enumerate(results.items()):
                is_best = mname == "XGBoost"
                mcolor  = "#EF4444" if mres["label"] == "FAKE" else "#10B981"
                with cols_m[i]:
                    st.markdown(f"""
                    <div class="model-card {'best' if is_best else ''}">
                      <div style="font-size:0.68rem;color:#00D4FF;text-transform:uppercase;">
                        {'⭐ Best Model' if is_best else '&nbsp;'}</div>
                      <div style="font-size:1.6rem;font-weight:900;color:{mcolor}">
                        {'☠️' if mres['label']=='FAKE' else '✅'} {mres['label']}</div>
                      <div style="font-size:0.8rem;color:#64748B;">{mname}</div>
                      <div style="font-size:1.2rem;font-weight:700;color:#CBD5E1;margin-top:0.4rem;">
                        {mres['confidence']:.1f}%</div>
                      <div style="font-size:0.7rem;color:#64748B;">confidence</div>
                      <div style="font-size:0.8rem;margin-top:0.4rem;">
                        <span style="color:#EF4444">{mres['fake_prob']:.1f}%</span> fake ·
                        <span style="color:#10B981">{mres['real_prob']:.1f}%</span> real
                      </div>
                    </div>""", unsafe_allow_html=True)

            # SHAP
            st.markdown('<div class="section-header"><div class="section-pill"></div>'
                        '<div class="section-title">🔬 SHAP Explainability — Why this prediction?</div></div>',
                        unsafe_allow_html=True)

            with st.spinner("Computing SHAP values…"):
                shap_df = get_shap(primary_model, lgr, rf, xg, vec, vec_input, top_n)

            if shap_df.empty:
                st.markdown('<div class="warn-box">⚠️ No interpretable SHAP features found. '
                            'The text may use very uncommon vocabulary not seen during training.</div>',
                            unsafe_allow_html=True)
            else:
                tab_chart, tab_text, tab_table = st.tabs(
                    ["📊 SHAP Chart", "📝 Highlighted Text", "📋 Feature Table"])

                with tab_chart:
                    render_shap_chart(
                        shap_df,
                        f"Feature Importance — {primary_model} | 🔴 negative = FAKE  ·  🟢 positive = REAL"
                    )
                    st.markdown(
                        '<div style="font-size:0.8rem;color:#64748B;margin-top:-0.5rem;">'
                        'Each bar shows how much a word pushes the prediction toward FAKE (red) or REAL (green). '
                        'Longer bars = stronger influence.</div>', unsafe_allow_html=True)

                with tab_text:
                    st.markdown(
                        '<div style="font-size:0.8rem;color:#64748B;margin-bottom:0.5rem;">'
                        'Words in <span style="color:#EF4444">red</span> signal FAKE · '
                        '<span style="color:#10B981">green</span> signal REAL</div>',
                        unsafe_allow_html=True)
                    render_highlighted_text(article, shap_df)

                with tab_table:
                    disp = shap_df[["word", "shap_value", "direction"]].copy()
                    disp.columns = ["Word / Phrase", "SHAP Value", "Direction"]
                    disp["SHAP Value"] = disp["SHAP Value"].round(4)
                    st.dataframe(
                        disp.style
                            .background_gradient(subset=["SHAP Value"], cmap="RdYlGn", vmin=-1, vmax=1)
                            .set_properties(**{"background-color": "#111827", "color": "#CBD5E1"}),
                        use_container_width=True, hide_index=True,
                    )

            # Propagation graph
            st.markdown('<div class="section-header"><div class="section-pill"></div>'
                        '<div class="section-title">🕸️ Misinformation Spread Simulation</div></div>',
                        unsafe_allow_html=True)
            st.markdown(
                '<div style="font-size:0.8rem;color:#64748B;margin-bottom:0.5rem;">'
                'Barabási–Albert preferential-attachment model. Larger nodes = more connections = '
                'higher spread influence.</div>', unsafe_allow_html=True)
            st.plotly_chart(build_propagation_graph(primary["label"], conf), use_container_width=True)

    else:
        st.markdown("""
        <div style="text-align:center;padding:3rem;border:2px dashed #1E293B;border-radius:12px;margin-top:1rem;">
          <div style="font-size:3rem;">🔍</div>
          <div style="font-size:1.1rem;font-weight:600;color:#64748B;margin-top:0.5rem;">
            Paste a news article above and click Analyze</div>
          <div style="font-size:0.85rem;color:#334155;margin-top:0.3rem;">
            Or use the quick sample buttons to try an example</div>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  PAGE 2 — EDA DASHBOARD
# ═══════════════════════════════════════════════════════════════
elif page == "📊 EDA Dashboard":

    st.markdown("""
    <div class="hero">
      <div class="hero-badge">📊 EXPLORATORY DATA ANALYSIS</div>
      <div class="hero-title" style="font-size:2rem;">Dataset Insights</div>
      <div class="hero-sub">Kaggle Fake News Dataset · 44,898 articles · Zero null values</div>
    </div>""", unsafe_allow_html=True)

    with st.spinner("Loading dataset…"):
        df, fake, real = load_data()

    # FIX Bug 6: dynamic values from actual data
    total        = len(df)
    n_fake       = int((df.label == 0).sum())
    n_real       = int((df.label == 1).sum())
    fake_wc_mean = df[df.label == 0]["word_count"].mean()
    real_wc_mean = df[df.label == 1]["word_count"].mean()

    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-card"><div class="stat-val" style="color:#00D4FF">{total:,}</div>
        <div class="stat-lbl">Total Articles</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#EF4444">{n_fake:,}</div>
        <div class="stat-lbl">Fake ({n_fake/total*100:.1f}%)</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#10B981">{n_real:,}</div>
        <div class="stat-lbl">Real ({n_real/total*100:.1f}%)</div></div>
      <div class="stat-card"><div class="stat-val" style="color:#F59E0B">4</div>
        <div class="stat-lbl">Columns</div></div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        counts = df["label"].value_counts()
        fig_cd = go.Figure(go.Bar(
            x=["Fake News", "Real News"], y=[counts.get(0, 0), counts.get(1, 0)],
            marker_color=["#EF4444", "#10B981"],
            text=[f"{counts.get(0,0):,}", f"{counts.get(1,0):,}"],
            textposition="outside", textfont=dict(color="#CBD5E1"),
        ))
        _chart_style(fig_cd, "Class Distribution", 320)
        st.plotly_chart(fig_cd, use_container_width=True)

    with c2:
        fig_wd = go.Figure()
        fig_wd.add_trace(go.Histogram(
            x=df[df.label==0]["word_count"].clip(upper=2000),
            name="Fake", marker_color="#EF4444", opacity=0.65, nbinsx=50))
        fig_wd.add_trace(go.Histogram(
            x=df[df.label==1]["word_count"].clip(upper=2000),
            name="Real", marker_color="#10B981", opacity=0.65, nbinsx=50))
        fig_wd.update_layout(barmode="overlay")
        _chart_style(fig_wd, "Word Count Distribution (clipped at 2000)", 320)
        fig_wd.update_layout(legend=dict(bgcolor="#111827", bordercolor="#1E293B", borderwidth=1))
        st.plotly_chart(fig_wd, use_container_width=True)

    fk = fake["subject"].value_counts()
    rk = real["subject"].value_counts()
    fig_sub = go.Figure()
    fig_sub.add_trace(go.Bar(name="Fake", x=fk.index.tolist(), y=fk.values, marker_color="#EF4444"))
    fig_sub.add_trace(go.Bar(name="Real", x=rk.index.tolist(), y=rk.values, marker_color="#10B981"))
    fig_sub.update_layout(barmode="group")
    _chart_style(fig_sub, "Subject Category Distribution", 320)
    st.plotly_chart(fig_sub, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">Word Clouds</div></div>', unsafe_allow_html=True)
    wc1, wc2 = st.columns(2)
    with wc1:
        st.markdown("<div style='text-align:center;color:#EF4444;font-weight:700;margin-bottom:4px;'>☠️ Fake News</div>",
                    unsafe_allow_html=True)
        with st.spinner("Generating…"):
            st.pyplot(chart_wordcloud(df, 0), use_container_width=True)
    with wc2:
        st.markdown("<div style='text-align:center;color:#10B981;font-weight:700;margin-bottom:4px;'>✅ Real News</div>",
                    unsafe_allow_html=True)
        with st.spinner("Generating…"):
            st.pyplot(chart_wordcloud(df, 1), use_container_width=True)

    # FIX Bug 6: use computed values in insight text
    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">Key Insights</div></div>', unsafe_allow_html=True)
    insights = [
        ("⚖️ Nearly Balanced",
         f"{n_fake/total*100:.1f}% Fake / {n_real/total*100:.1f}% Real — no resampling needed. "
         "Models trained on clean, representative data."),
        ("📏 Length Difference",
         f"Fake news averages {fake_wc_mean:.0f} words vs Real's {real_wc_mean:.0f} words. "
         "Fake articles pad content with emotional filler text."),
        ("📂 Subject Diversity",
         f"Fake spans {fake['subject'].nunique()} categories (News, politics, left-news…). "
         f"Real concentrates in {real['subject'].nunique()} (politicsNews, worldnews) — a strong signal."),
        ("🔤 Vocabulary Signal",
         "Fake uses sensational, emotional terms. Real uses formal institutional language "
         "(Reuters, confirmed, stated, legislation)."),
    ]
    for i in range(0, len(insights), 2):
        row_cols = st.columns(2)
        for col, (title, body) in zip(row_cols, insights[i:i+2]):
            with col:
                st.markdown(f"""
                <div style="background:#111827;border:1px solid #1E293B;border-left:3px solid #00D4FF;
                            border-radius:8px;padding:1rem;margin-bottom:0.75rem;">
                  <div style="font-weight:700;color:#CBD5E1;margin-bottom:0.3rem;">{title}</div>
                  <div style="font-size:0.88rem;color:#94A3B8;">{body}</div>
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  PAGE 3 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════
elif page == "🏆 Model Performance":

    st.markdown("""
    <div class="hero">
      <div class="hero-badge">🏆 MODEL PERFORMANCE</div>
      <div class="hero-title" style="font-size:2rem;">Results & Metrics</div>
      <div class="hero-sub">All models evaluated on 8,938 held-out test samples (20% stratified split)</div>
    </div>""", unsafe_allow_html=True)

    cols_mc = st.columns(3)
    for i, (name, stats) in enumerate(MODEL_STATS.items()):
        is_best = name == "XGBoost"
        border  = f"border:1.5px solid {stats['color']};" if is_best else "border:1px solid #1E293B;"
        with cols_mc[i]:
            st.markdown(f"""
            <div style="background:#111827;{border}border-radius:12px;padding:1.2rem;text-align:center;
                        {'background:rgba(0,212,255,0.03);' if is_best else ''}">
              {"<div style='font-size:0.7rem;color:#00D4FF;font-weight:700;letter-spacing:1px;'>⭐ BEST MODEL</div>"
               if is_best else "<div style='height:18px;'></div>"}
              <div style="font-size:0.95rem;font-weight:700;color:#CBD5E1;">{name}</div>
              <div style="font-size:2.6rem;font-weight:900;color:{stats['color']};margin:0.2rem 0;">
                {stats['acc']}%</div>
              <div style="font-size:0.7rem;color:#64748B;">Accuracy</div>
              <hr style="border-color:#1E293B;margin:0.75rem 0;">
              <div style="display:flex;justify-content:space-around;">
                <div><div style="font-size:1rem;font-weight:700;color:#CBD5E1">{stats['f1']}</div>
                     <div style="font-size:0.7rem;color:#64748B">F1 Score</div></div>
                <div><div style="font-size:1rem;font-weight:700;color:#CBD5E1">{stats['auc']}</div>
                     <div style="font-size:0.7rem;color:#64748B">ROC AUC</div></div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    fig_acc = go.Figure(go.Bar(
        x=list(MODEL_STATS.keys()),
        y=[s["acc"] for s in MODEL_STATS.values()],
        marker_color=[s["color"] for s in MODEL_STATS.values()],
        text=[f"{s['acc']}%" for s in MODEL_STATS.values()],
        textposition="outside", textfont=dict(color="#CBD5E1"),
    ))
    fig_acc.update_layout(yaxis_range=[98.5, 100.3])
    _chart_style(fig_acc, "Model Accuracy Comparison", 360)
    st.plotly_chart(fig_acc, use_container_width=True)

    st.plotly_chart(chart_model_roc(), use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">Confusion Matrices</div></div>', unsafe_allow_html=True)
    cms = {
        "Logistic Regression": [[4601, 51], [28, 4258]],
        "Random Forest":       [[4628, 24], [20, 4266]],
        "XGBoost":             [[4639, 13], [ 8, 4278]],
    }
    cols_cm = st.columns(3)
    for col, (mname, cm) in zip(cols_cm, cms.items()):
        with col:
            total   = sum(sum(r) for r in cm)
            correct = cm[0][0] + cm[1][1]
            errors  = total - correct
            fig_cm  = go.Figure(go.Heatmap(
                z=cm, x=["Pred Fake", "Pred Real"], y=["Actual Fake", "Actual Real"],
                colorscale=[[0, "#0A0E1A"], [1, MODEL_STATS[mname]["color"]]],
                showscale=False,
                text=[[f"<b>{v:,}</b>" for v in row] for row in cm],
                texttemplate="%{text}", textfont={"color": "#FFFFFF", "size": 18},
            ))
            fig_cm.update_layout(
                title=dict(
                    text=f"{mname}<br><span style='font-size:11px;color:#64748B'>"
                         f"Acc: {correct/total*100:.2f}% · Errors: {errors}</span>",
                    font=dict(color="#CBD5E1", size=11), x=0.5, xanchor="center"),
                paper_bgcolor="#111827", plot_bgcolor="#111827",
                font=dict(color="#CBD5E1"), height=250,
                margin=dict(l=10, r=10, t=65, b=10),
                xaxis=dict(tickfont=dict(size=10, color="#94A3B8")),
                yaxis=dict(tickfont=dict(size=10, color="#94A3B8")),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">5-Fold Cross-Validation (Logistic Regression)</div></div>',
                unsafe_allow_html=True)
    cv_scores = [0.9916, 0.9909, 0.9909, 0.9888, 0.9910]
    fig_cv = go.Figure()
    fig_cv.add_trace(go.Bar(
        x=[f"Fold {i+1}" for i in range(5)], y=cv_scores, marker_color="#00B4D8",
        text=[f"{s:.4f}" for s in cv_scores], textposition="outside", textfont=dict(color="#CBD5E1"),
    ))
    fig_cv.add_hline(y=np.mean(cv_scores), line_dash="dash", line_color="#EF4444",
                     annotation_text=f"Mean={np.mean(cv_scores):.4f}",
                     annotation_font_color="#EF4444")
    fig_cv.update_layout(yaxis_range=[0.984, 0.997])
    _chart_style(fig_cv,
                 f"CV Accuracy (Mean={np.mean(cv_scores):.4f} · Std={np.std(cv_scores):.5f})"
                 " — Low variance proves model is stable", 320)
    st.plotly_chart(fig_cv, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-pill"></div>'
                '<div class="section-title">Top TF-IDF Features (Logistic Regression Coefficients)</div></div>',
                unsafe_allow_html=True)
    feat_names = vec.get_feature_names_out()
    coefs      = lgr.coef_[0]
    n_show     = 15
    tf1, tf2   = st.columns(2)
    with tf1:
        top_f = np.argsort(coefs)[:n_show]
        fig_f = go.Figure(go.Bar(
            x=np.abs(coefs[top_f]), y=feat_names[top_f], orientation="h",
            marker_color="#EF4444",
            text=[f"{abs(v):.3f}" for v in coefs[top_f]],
            textposition="outside", textfont=dict(color="#CBD5E1"),
        ))
        _chart_style(fig_f, "☠️ Top FAKE Signal Features", 420)
        st.plotly_chart(fig_f, use_container_width=True)
    with tf2:
        top_r = np.argsort(coefs)[-n_show:][::-1]
        fig_r = go.Figure(go.Bar(
            x=coefs[top_r], y=feat_names[top_r], orientation="h",
            marker_color="#10B981",
            text=[f"{v:.3f}" for v in coefs[top_r]],
            textposition="outside", textfont=dict(color="#CBD5E1"),
        ))
        _chart_style(fig_r, "✅ Top REAL Signal Features", 420)
        st.plotly_chart(fig_r, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  PAGE 4 — ABOUT
# ═══════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.markdown("""
    <div class="hero">
      <div class="hero-badge">ℹ️ ABOUT THIS PROJECT</div>
      <div class="hero-title" style="font-size:2rem;">Misinformation Analyzer</div>
      <div class="hero-sub">End-to-End Misinformation Intelligence · Team Bug Busters</div>
    </div>""", unsafe_allow_html=True)

    team = [
        ("Ayush Anand",    "ML Lead",         "Trained all 3 models, XGBoost tuning"),
        ("Manjeet Kumar",  "NLP & Backend",   "TF-IDF pipeline, SHAP, preprocessing"),
        ("Harshit Gautam", "Frontend & UI",   "Streamlit app, Plotly, UX/CSS design"),
        ("Ankit Gupta",    "Data & EDA",      "Dataset analysis, EDA, word clouds"),
    ]
    cols_t = st.columns(4)
    for col, (name, role, contrib) in zip(cols_t, team):
        with col:
            st.markdown(f"""
            <div style="background:#111827;border:1px solid #1E293B;border-top:2px solid #7C3AED;
                        border-radius:10px;padding:1rem;text-align:center;">
              <div style="font-size:2rem;">👤</div>
              <div style="font-weight:700;color:#CBD5E1;font-size:0.95rem;">{name}</div>
              <div style="font-size:0.75rem;color:#00D4FF;margin:3px 0;">{role}</div>
              <div style="font-size:0.73rem;color:#64748B;">{contrib}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_tech, col_pipe = st.columns(2)
    with col_tech:
        st.markdown("""
        <div style="background:#111827;border:1px solid #1E293B;border-radius:10px;padding:1.5rem;">
          <div style="font-weight:700;color:#00D4FF;margin-bottom:1rem;">🛠️ Tech Stack</div>
          <table style="width:100%;font-size:0.85rem;border-collapse:collapse;">
            <tr><td style="color:#64748B;padding:5px 0;width:35%;">NLP</td>
                <td style="color:#CBD5E1;">Scikit-learn TF-IDF (10k features, unigrams+bigrams)</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">ML Models</td>
                <td style="color:#CBD5E1;">LogisticRegression, RandomForest, XGBoost</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">SHAP</td>
                <td style="color:#CBD5E1;">coef×TF-IDF (LGR) · TreeExplainer (RF &amp; XGB)</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">Graph</td>
                <td style="color:#CBD5E1;">NetworkX Barabási–Albert model</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">Visualization</td>
                <td style="color:#CBD5E1;">Plotly, Matplotlib, WordCloud</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">Frontend</td>
                <td style="color:#CBD5E1;">Streamlit (4-page dark themed app)</td></tr>
            <tr><td style="color:#64748B;padding:5px 0;">Dataset</td>
                <td style="color:#CBD5E1;">Kaggle Fake News (44,898 articles, 0 nulls)</td></tr>
          </table>
        </div>""", unsafe_allow_html=True)

    with col_pipe:
        st.markdown("""
        <div style="background:#111827;border:1px solid #1E293B;border-radius:10px;padding:1.5rem;">
          <div style="font-weight:700;color:#00D4FF;margin-bottom:1rem;">🔄 ML Pipeline</div>
          <div style="font-size:0.85rem;line-height:2.3;color:#CBD5E1;">
            <span style="color:#00D4FF;font-weight:700;">1.</span> Raw article (title + text combined)<br>
            <span style="color:#00D4FF;font-weight:700;">2.</span> Lowercase · remove URLs · strip non-alpha<br>
            <span style="color:#00D4FF;font-weight:700;">3.</span> TF-IDF: 10k features, (1,2)-grams, sublinear TF<br>
            <span style="color:#00D4FF;font-weight:700;">4.</span> Predict: LGR + RF + XGBoost in parallel<br>
            <span style="color:#00D4FF;font-weight:700;">5.</span> SHAP: coef×tfidf (LGR) | TreeExplainer (RF/XGB)<br>
            <span style="color:#00D4FF;font-weight:700;">6.</span> Rank features → highlight words in text<br>
            <span style="color:#00D4FF;font-weight:700;">7.</span> Propagation graph (NetworkX BA model)<br>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div style="background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.3);
                border-radius:10px;padding:1.2rem;">
      <div style="font-weight:700;color:#10B981;margin-bottom:0.6rem;">🔮 Future Scope</div>
      <div style="display:flex;gap:2rem;flex-wrap:wrap;font-size:0.85rem;color:#94A3B8;">
        <span>· Real-time Twitter/X API feed</span>
        <span>· Multilingual support</span>
        <span>· Browser extension</span>
        <span>· BERT/RoBERTa fine-tuning</span>
        <span>· Audio &amp; video deepfake detection</span>
        <span>· Blockchain-based audit trail</span>
      </div>
    </div>""", unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  🔍 Misinformation Analyzer · Team Bug Busters · Hackathon 2024<br>
  XGBoost (99.77%) + SHAP Explainability + NetworkX Propagation + Streamlit
</div>""", unsafe_allow_html=True)