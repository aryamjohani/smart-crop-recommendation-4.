"""Smart Crop Recommendation System - Streamlit app.

Run with:  streamlit run app.py
The app loads the pre-trained Random Forest (random_forest_model.pkl) and the
evaluation results exported from the notebook pipeline (model_metadata.json).
It never retrains.
"""
import base64
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import FEATURES, MODEL_PATH, META_PATH, load_metadata, load_model, predict_crop

BASE = Path(__file__).parent
ASSETS = BASE / "assets"

st.set_page_config(page_title="Smart Crop Recommendation System",
                   page_icon=str(ASSETS / "logo.png"), layout="wide")

# ---------------------------------------------------------------- palette
DARK, GREEN, LIGHT, BEIGE, SAND = "#1F4D2E", "#2E7D32", "#A8D57E", "#F6F1E7", "#DEC496"

PAGES = ["Home", "Crop Recommendation", "Model Performance", "About the Project"]
PAGE_ICONS = {"Home": "🏡", "Crop Recommendation": "🌱", "Model Performance": "📊",
              "About the Project": "📘"}

CROP_ICON = {"rice": "🌾", "maize": "🌽", "banana": "🍌", "mango": "🥭", "grapes": "🍇",
             "watermelon": "🍉", "muskmelon": "🍈", "apple": "🍎", "orange": "🍊",
             "papaya": "🍈", "coconut": "🥥", "coffee": "☕", "cotton": "🌿", "jute": "🌿",
             "pomegranate": "🍎", "chickpea": "🫘", "kidneybeans": "🫘", "pigeonpeas": "🫘",
             "mothbeans": "🫘", "mungbean": "🫘", "blackgram": "🫘", "lentil": "🫘"}

# ---------------------------------------------------------------- styles
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, label, input {{ font-family: 'Inter', system-ui, sans-serif; }}
h1, h2, h3, .serif {{ font-family: 'Fraunces', Georgia, serif !important; color: {DARK} !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1150px; }}
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid #E5DDC8; }}
[data-testid="stSidebar"] .stRadio label p {{ font-size: 1rem; }}
.brand {{ display:flex; align-items:center; gap:.7rem; margin-bottom:1rem; }}
.brand img {{ width:46px; height:46px; }}
.brand b {{ font-family:'Fraunces',Georgia,serif; color:{DARK}; font-size:1.1rem; line-height:1.15; }}
.hero {{ position:relative; border-radius:22px; overflow:hidden; min-height:340px;
        box-shadow:0 10px 30px rgba(31,77,46,.18); background-size:cover; background-position:center;
        display:flex; align-items:flex-end; }}
.hero .overlay {{ width:100%; padding:2.2rem 2.4rem;
        background:linear-gradient(0deg, rgba(20,52,31,.88) 0%, rgba(20,52,31,.55) 55%, rgba(20,52,31,0) 100%); }}
.hero h1 {{ color:#fff !important; font-size:clamp(1.9rem, 4.5vw, 3.1rem); margin:0 0 .5rem 0; line-height:1.1; }}
.hero p {{ color:#F3EEDC; font-size:clamp(1rem, 2vw, 1.2rem); max-width:640px; margin:0; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:1rem; margin:1.2rem 0; }}
.card {{ background:#fff; border-radius:16px; padding:1.2rem 1.3rem; border:1px solid #E9E1CC;
        box-shadow:0 2px 10px rgba(31,77,46,.07); }}
.card .big {{ font-family:'Fraunces',Georgia,serif; color:{DARK}; font-size:1.7rem; font-weight:700; }}
.card .lbl {{ color:#4B5A4F; }}
.step {{ display:flex; gap:.9rem; align-items:flex-start; }}
.step .n {{ flex:0 0 38px; height:38px; border-radius:50%; background:{DARK}; color:#fff; display:flex;
        align-items:center; justify-content:center; font-weight:600; }}
.step b {{ color:{DARK}; }}
.result {{ background:linear-gradient(135deg,#fff 0%,#EEF6E6 100%); border:1px solid #CFE3BD; border-radius:22px;
        padding:2rem; text-align:center; box-shadow:0 8px 24px rgba(31,77,46,.12); }}
.result .small {{ color:#4B5A4F; letter-spacing:.02em; }}
.result .crop {{ font-family:'Fraunces',Georgia,serif; color:{DARK}; font-size:clamp(2.4rem,7vw,4rem); font-weight:700; line-height:1.1; }}
.result .icon {{ font-size:3.2rem; }}
.best {{ background:{DARK}; color:#fff; border-radius:18px; padding:1.4rem 1.6rem; box-shadow:0 8px 22px rgba(31,77,46,.25); }}
.best h3 {{ color:#fff !important; margin:0 0 .3rem 0; }}
.best .tag {{ background:{LIGHT}; color:{DARK}; border-radius:999px; padding:.15rem .7rem; font-size:.8rem; font-weight:600; }}
div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
div[data-testid="stFormSubmitButton"] > button {{ background:{DARK}; border:none; color:#fff; border-radius:12px;
        padding:.7rem 1.4rem; font-weight:600; font-size:1.05rem; box-shadow:0 3px 10px rgba(31,77,46,.25); }}
div.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover {{ background:{GREEN}; color:#fff; }}
div.stButton > button[kind="secondary"] {{ border-radius:12px; border:1px solid {DARK}; color:{DARK}; background:#fff; padding:.6rem 1.2rem; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:16px; }}
@media (max-width:640px) {{ .hero .overlay {{ padding:1.3rem; }} .block-container {{ padding-left:1rem; padding-right:1rem; }} }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_meta():
    return load_metadata()


@st.cache_data
def b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def go_to(page):
    st.session_state["page"] = page


def nav_button(label, page, kind="secondary", key=None):
    st.button(label, on_click=go_to, args=(page,), type=kind, key=key, use_container_width=False)


def fmt_pct(x):
    return f"{x * 100:.2f}%"


# Load model + metadata once; stop with a clear message if files are missing.
if not (MODEL_PATH.exists() and META_PATH.exists()):
    st.error("Model files not found. Run `python model.py` once to create "
             "`random_forest_model.pkl` and `model_metadata.json`, then restart the app.")
    st.stop()

model, meta = get_model(), get_meta()
if list(getattr(model, "feature_names_in_", FEATURES)) != FEATURES:
    st.error("The saved model expects different features than the app. Re-run `python model.py`.")
    st.stop()

ranges = meta["feature_ranges"]
results_df = pd.DataFrame(meta["results"])
METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]

# ---------------------------------------------------------------- session state
st.session_state.setdefault("page", "Home")
st.session_state.setdefault("result", None)
st.session_state.setdefault("form_id", 0)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"""<div class="brand"><img src="data:image/png;base64,{b64(str(ASSETS / 'logo.png'))}">
        <b>Smart Crop<br>Recommendation</b></div>""", unsafe_allow_html=True)
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed",
             format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
    st.caption("Random Forest model · 7 input features · 22 crop classes")

page = st.session_state["page"]


# ================================================================= HOME
def page_home():
    hero = b64(str(ASSETS / "agriculture.jpg"))
    st.markdown(f"""
    <div class="hero" style="background-image:url('data:image/jpeg;base64,{hero}')">
      <div class="overlay">
        <h1>Smart Crop Recommendation System</h1>
        <p>Choose the right crop for your soil and environmental conditions using Machine Learning.</p>
      </div>
    </div>""", unsafe_allow_html=True)

    st.write("")
    nav_button("Start Recommendation", "Crop Recommendation", kind="primary", key="home_start")

    st.markdown(f"""
    <div class="grid">
      <div class="card"><div class="big">🧪 {len(FEATURES)}</div><div class="lbl">Input Features</div></div>
      <div class="card"><div class="big">🌾 {len(meta['classes'])}</div><div class="lbl">Crop Classes</div></div>
      <div class="card"><div class="big">🤖 ML</div><div class="lbl">Machine Learning Powered</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown("## How it works")
    st.markdown("""
    <div class="grid">
      <div class="card step"><div class="n">1</div><div><b>Enter your data</b><br>Provide soil and environmental values.</div></div>
      <div class="card step"><div class="n">2</div><div><b>Model analysis</b><br>Our Machine Learning model analyzes the values.</div></div>
      <div class="card step"><div class="n">3</div><div><b>Get the result</b><br>Receive the recommended crop.</div></div>
    </div>""", unsafe_allow_html=True)


# ================================================================= RECOMMENDATION
FIELDS = {
    # key: (label, help text, step, fmt, hard_min, hard_max)
    "N": ("Nitrogen (N)", "Nitrogen content of the soil.", 1.0, "%.1f", 0.0, None),
    "P": ("Phosphorus (P)", "Phosphorus content of the soil.", 1.0, "%.1f", 0.0, None),
    "K": ("Potassium (K)", "Potassium content of the soil.", 1.0, "%.1f", 0.0, None),
    "temperature": ("Temperature (°C)", "Average temperature in degrees Celsius.", 0.1, "%.2f", -273.15, None),
    "humidity": ("Humidity (%)", "Relative humidity, from 0 to 100 %.", 0.1, "%.2f", 0.0, 100.0),
    "ph": ("Soil pH", "Soil pH value (pH scale runs from 0 to 14).", 0.1, "%.2f", 0.0, 14.0),
    "rainfall": ("Rainfall (mm)", "Rainfall in millimetres. Cannot be negative.", 1.0, "%.2f", 0.0, None),
}


def validate(vals):
    """Return (errors, warnings). Hard rules are physical limits only; the dataset
    range is used just for a warning because the model is unreliable outside it."""
    errors, warnings = [], []
    for k, (label, _, _, _, lo, hi) in FIELDS.items():
        v = vals[k]
        if v is None:
            errors.append(f"{label}: please enter a value.")
            continue
        if v != v:  # NaN
            errors.append(f"{label}: not a valid number.")
        elif lo is not None and v < lo:
            errors.append(f"{label}: must be at least {lo:g}.")
        elif hi is not None and v > hi:
            errors.append(f"{label}: must be at most {hi:g}.")
        else:
            dmin, dmax = ranges[k]
            if v < dmin or v > dmax:
                warnings.append(f"{label}: {v:g} is outside the range seen in the training data "
                                f"({dmin:g} – {dmax:g}); the prediction may be less reliable.")
    return errors, warnings


def number_field(k, container):
    label, hlp, step, fmt, lo, hi = FIELDS[k]
    dmin, dmax = ranges[k]
    with container:
        return st.number_input(label, value=None, min_value=lo, max_value=hi, step=step, format=fmt,
                               placeholder=f"e.g. {(dmin + dmax) / 2:.0f}",
                               help=f"{hlp} Training-data range: {dmin:g} – {dmax:g}.",
                               key=f"{k}_{st.session_state['form_id']}")


def reset_form():
    st.session_state["result"] = None
    st.session_state["form_id"] += 1


def page_recommend():
    st.markdown("# Crop Recommendation")
    st.write("Enter all seven values. The trained Random Forest model will predict the most suitable crop.")

    res = st.session_state["result"]
    if res is None:
        with st.form("crop_form", border=False):
            with st.container(border=True):
                st.markdown("### 🌱 Soil Nutrients")
                c = st.columns(3)
                n = number_field("N", c[0]); p = number_field("P", c[1]); k = number_field("K", c[2])
            with st.container(border=True):
                st.markdown("### 🌦️ Environmental Conditions")
                c = st.columns(3)
                t = number_field("temperature", c[0]); h = number_field("humidity", c[1])
                r = number_field("rainfall", c[2])
            with st.container(border=True):
                st.markdown("### 🧫 Soil Properties")
                c = st.columns(3)
                ph = number_field("ph", c[0])
            submitted = st.form_submit_button("Get Recommendation", type="primary", use_container_width=True)

        if submitted:
            vals = {"N": n, "P": p, "K": k, "temperature": t, "humidity": h, "ph": ph, "rainfall": r}
            errors, warnings = validate(vals)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                for w in warnings:
                    st.warning(w)
                try:
                    crop, top3 = predict_crop(model, vals)
                except Exception as exc:  # never crash the UI
                    st.error(f"Prediction failed: {exc}")
                else:
                    st.session_state["result"] = {"crop": crop, "top3": top3, "vals": vals, "warnings": warnings}
                    st.rerun()
        return

    # ---------- result view
    crop = res["crop"]
    for w in res["warnings"]:
        st.warning(w)
    st.markdown(f"""
    <div class="result">
      <div class="small">Recommended Crop</div>
      <div class="icon">{CROP_ICON.get(crop, '🌱')}</div>
      <div class="crop">{crop.title()}</div>
      <p class="small" style="margin-top:.8rem">This recommendation is based on the seven values you submitted.</p>
    </div>""", unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### Your input summary")
        units = {"temperature": "°C", "humidity": "%", "rainfall": "mm", "ph": "", "N": "", "P": "", "K": ""}
        summary = pd.DataFrame({
            "Feature": [FIELDS[f][0] for f in FEATURES],
            "Value": [f"{res['vals'][f]:g} {units[f]}".strip() for f in FEATURES]})
        st.dataframe(summary, hide_index=True, use_container_width=True)
    with right:
        st.markdown("### Model score")
        for name, score in res["top3"]:
            st.write(f"**{name.title()}** — {score * 100:.0f}%")
            st.progress(min(max(score, 0.0), 1.0))
        st.caption("This is the Random Forest model's prediction score (share of trees voting for each crop). "
                   "It is not a guaranteed probability of real-world crop success.")

    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        st.button("Try Again", on_click=reset_form, type="primary", key="try_again")
    with c2:
        nav_button("Back to Home", "Home", key="back_home")


# ================================================================= PERFORMANCE
def page_performance():
    st.markdown("# Model Performance")
    st.write(f"Three models were evaluated on the same held-out test set of **{meta['n_test']} samples** "
             f"(75/25 stratified split, random_state=42). Values below are the notebook pipeline's results.")

    best = results_df.loc[results_df["Accuracy"].idxmax()]
    st.markdown(f"""
    <div class="best"><span class="tag">Selected model</span>
      <h3>{best['Model']}</h3>
      <div>Test accuracy <b>{fmt_pct(best['Accuracy'])}</b> · {meta['rf_correct']} of {meta['n_test']} test samples classified correctly
      · Precision {fmt_pct(best['Precision'])} · Recall {fmt_pct(best['Recall'])} · F1-score {fmt_pct(best['F1-score'])}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("### Comparison table")
    table = results_df.copy()
    for m in METRICS:
        table[m] = table[m].map(fmt_pct)
    table.insert(1, "Selected", ["★" if m == best["Model"] else "" for m in table["Model"]])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Precision, Recall and F1-score are macro-averaged over the 22 crop classes.")

    colors = {"KNN": SAND, "Decision Tree": LIGHT, "Random Forest": DARK}
    st.markdown("### Accuracy comparison")
    fig = go.Figure(go.Bar(x=results_df["Model"], y=results_df["Accuracy"] * 100,
                           marker_color=[colors[m] for m in results_df["Model"]],
                           text=[fmt_pct(a) for a in results_df["Accuracy"]], textposition="outside"))
    fig.update_layout(yaxis=dict(title="Accuracy (%)", range=[90, 100.5]), xaxis_title="Model",
                      height=380, margin=dict(t=20, b=20), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Note: the y-axis starts at 90% (as in the notebook) to make small differences visible.")

    st.markdown("### All evaluation metrics")
    fig2 = go.Figure()
    shades = [DARK, GREEN, LIGHT, SAND]
    for m, col in zip(METRICS, shades):
        fig2.add_bar(name=m, x=results_df["Model"], y=results_df[m] * 100, marker_color=col)
    fig2.update_layout(barmode="group", yaxis=dict(title="Score (%)", range=[90, 100.5]), height=400,
                       margin=dict(t=20, b=20), legend=dict(orientation="h", y=-0.2),
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Why Random Forest?")
    dt = results_df.loc[results_df["Model"] == "Decision Tree", "Accuracy"].iloc[0]
    st.write(f"Random Forest was selected because it achieved the highest test accuracy "
             f"({fmt_pct(best['Accuracy'])}), ahead of Decision Tree ({fmt_pct(dt)}) and KNN "
             f"({fmt_pct(results_df.loc[results_df['Model'] == 'KNN', 'Accuracy'].iloc[0])}). "
             f"The gap to Decision Tree is small, so this reflects performance on this particular test split, "
             f"not a guarantee for every real-world situation.")

    st.markdown("### Random Forest feature importance")
    imp = pd.Series(meta["feature_importance"]).sort_values()
    fig3 = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=GREEN))
    fig3.update_layout(height=340, margin=dict(t=10, b=10), xaxis_title="Importance",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)


# ================================================================= ABOUT
def page_about():
    st.markdown("# About the Project")
    st.markdown("""
    <div class="card"><h3>Project Overview</h3>
    The Smart Crop Recommendation System is a Machine Learning application designed to recommend a suitable
    crop based on soil nutrients and environmental conditions.</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="card"><h3>Machine Learning Task</h3>Multi-class Classification.</div>""",
                    unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="card"><h3>Input Features</h3>
        • Nitrogen<br>• Phosphorus<br>• Potassium<br>• Temperature<br>• Humidity<br>• pH<br>• Rainfall</div>""",
                    unsafe_allow_html=True)
        st.write("")
        st.markdown(f"""<div class="card"><h3>Dataset</h3>Crop Recommendation Dataset containing
        {len(meta['classes'])} crop classes ({meta['n_samples']} samples).</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card"><h3>Models Used</h3>
        • K-Nearest Neighbors (KNN)<br>• Decision Tree<br>• Random Forest</div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="card"><h3>Selected Model</h3>Random Forest.</div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="card"><h3>Tools and Libraries</h3>
        • Python<br>• Pandas<br>• NumPy<br>• Scikit-learn<br>• Streamlit<br>• Matplotlib / Plotly</div>""",
                    unsafe_allow_html=True)

    with st.expander("The 22 crop classes in the dataset"):
        st.write(", ".join(c.title() for c in meta["classes"]))


{"Home": page_home, "Crop Recommendation": page_recommend,
 "Model Performance": page_performance, "About the Project": page_about}[page]()
