import os, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ══ PAGE CONFIG ═══════════════════════════════════════════════════════════
st.set_page_config(page_title="AquaSense", page_icon="💧", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0a0e1a; }
.aq-header { text-align:center; padding:2.5rem 0 1.5rem; }
.aq-header h1 { font-family:'Space Mono',monospace; font-size:2.4rem;
    font-weight:700; color:#e8f4fd; letter-spacing:-1px; margin:0; }
.aq-header p  { color:#5a7a9a; font-size:0.9rem; margin:0.3rem 0 0;
    letter-spacing:0.08em; text-transform:uppercase; }
.aq-card { background:#111827; border:1px solid #1e2d42;
    border-radius:16px; padding:1.6rem 1.8rem; margin-bottom:1.2rem; }
.aq-card-title { font-family:'Space Mono',monospace; font-size:0.7rem;
    letter-spacing:0.15em; text-transform:uppercase;
    color:#3a7bd5; margin-bottom:0.3rem; }
.aq-result-safe   { background:linear-gradient(135deg,#0d2b1a,#0a2520);
    border:1px solid #1a5c38; border-radius:16px; padding:2rem;
    text-align:center; margin:1.5rem 0; }
.aq-result-unsafe { background:linear-gradient(135deg,#2b0d0d,#250a0a);
    border:1px solid #5c1a1a; border-radius:16px; padding:2rem;
    text-align:center; margin:1.5rem 0; }
.aq-result-label   { font-family:'Space Mono',monospace; font-size:0.7rem;
    letter-spacing:0.2em; text-transform:uppercase; margin-bottom:0.4rem; }
.aq-result-verdict { font-family:'Space Mono',monospace; font-size:2.6rem;
    font-weight:700; line-height:1.1; }
.aq-result-sub     { font-size:0.85rem; margin-top:0.5rem; opacity:0.7; }
.aq-conf-wrap      { background:#1a2436; border-radius:8px; height:8px;
    overflow:hidden; margin:0.6rem 0 0.2rem; }
.aq-conf-fill-safe   { height:100%; background:#22c55e; border-radius:8px; }
.aq-conf-fill-unsafe { height:100%; background:#ef4444; border-radius:8px; }
.aq-gauge-grid { display:grid; grid-template-columns:1fr 1fr;
    gap:0.8rem; margin-top:1.2rem; }
.aq-gauge-box  { background:#111827; border:1px solid #1e2d42;
    border-radius:12px; padding:0.9rem 1rem; }
.aq-gauge-title { font-size:0.72rem; color:#5a7a9a; text-transform:uppercase;
    letter-spacing:0.1em; margin-bottom:0.3rem; }
.aq-gauge-row   { display:flex; align-items:center; gap:8px; }
.aq-gauge-num   { font-family:'Space Mono',monospace; font-size:1.1rem;
    font-weight:700; color:#e8f4fd; min-width:64px; }
.aq-gauge-track { flex:1; background:#1a2436; border-radius:6px;
    height:6px; overflow:hidden; }
.aq-gauge-fill-ok   { height:100%; background:#22c55e; border-radius:6px; }
.aq-gauge-fill-warn { height:100%; background:#f59e0b; border-radius:6px; }
.aq-gauge-fill-bad  { height:100%; background:#ef4444; border-radius:6px; }
.aq-violation { background:#1f1008; border:1px solid #4a2800;
    border-radius:8px; padding:0.5rem 0.8rem; font-size:0.82rem;
    color:#f97316; margin-top:0.4rem; }
.aq-footer { text-align:center; padding:2rem 0 1rem; font-size:0.75rem;
    color:#2a3a4a; letter-spacing:0.05em; }
.stButton > button { width:100%; background:#1a3a6b; color:#e8f4fd;
    border:1px solid #2a5aab; border-radius:10px;
    font-family:'Space Mono',monospace; font-size:0.85rem;
    letter-spacing:0.1em; padding:0.7rem; margin-top:0.5rem; }
.stButton > button:hover { background:#2a5aab; border-color:#3a7bd5; }
label { color:#8aacc8 !important; font-size:0.82rem !important; }
</style>
""", unsafe_allow_html=True)


# ══ LOAD MODEL ════════════════════════════════════════════════════════════
BASE = os.path.dirname(os.path.abspath(__file__))
MDIR = os.path.join(BASE, "model")

@st.cache_resource
def load_artefacts():
    import joblib
    model  = joblib.load(os.path.join(MDIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MDIR, "scaler.pkl"))
    with open(os.path.join(MDIR, "meta.json")) as f:
        meta = json.load(f)
    return model, scaler, meta

try:
    model, scaler, meta = load_artefacts()
    feature_names = meta["features"]
    model_auc     = meta.get("auc", 0.0)
    MODEL_OK      = True
except Exception as e:
    MODEL_OK = False
    st.error(f"⚠ Model not found. Run `python main.py` first.\n\n{e}")


# ══ WHO THRESHOLDS ════════════════════════════════════════════════════════
WHO = {"ph": (6.5, 8.5), "Solids": (0, 500),
       "Trihalomethanes": (0, 80), "Sulfate": (0, 250)}

def who_violations(ph, solids, thm, sulfate):
    v = []
    if not (6.5 <= ph <= 8.5):        v.append(f"pH {ph:.1f} outside 6.5–8.5")
    if solids > 500:                   v.append(f"TDS {solids:.0f} mg/L > 500")
    if thm    > 80:                    v.append(f"Trihalomethanes {thm:.1f} µg/L > 80")
    if sulfate > 250:                  v.append(f"Sulfate {sulfate:.0f} mg/L > 250")
    return v


# ══ HEADER ════════════════════════════════════════════════════════════════
st.markdown("""
<div class="aq-header">
  <h1>💧 AquaSense</h1>
  <p>Water Potability · Stacking Ensemble · SHAP Explanations</p>
</div>""", unsafe_allow_html=True)

if not MODEL_OK:
    st.stop()


# ══ INPUT PANEL ═══════════════════════════════════════════════════════════
st.markdown('<div class="aq-card-title">Enter water sample readings</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    ph             = st.slider("pH",                    0.0,  14.0,   7.0, 0.1)
    hardness       = st.slider("Hardness (mg/L)",       0.0, 500.0, 196.0, 1.0)
    solids         = st.slider("Solids / TDS (mg/L)",   0.0, 50000.0, 10000.0, 100.0)
    chloramines    = st.slider("Chloramines (mg/L)",    0.0,  15.0,   7.0, 0.1)
    sulfate        = st.slider("Sulfate (mg/L)",        0.0, 500.0, 250.0, 1.0)
with col2:
    conductivity   = st.slider("Conductivity (µS/cm)", 0.0, 1000.0, 420.0, 1.0)
    organic_carbon = st.slider("Organic Carbon (mg/L)",0.0,   30.0,  14.0, 0.1)
    thm            = st.slider("Trihalomethanes (µg/L)",0.0, 200.0,  66.0, 0.5)
    turbidity      = st.slider("Turbidity (NTU)",      0.0,   10.0,   3.8, 0.1)

analyse = st.button("⟳  ANALYSE SAMPLE")


# ══ PREDICTION ════════════════════════════════════════════════════════════
if analyse:
    # Build raw feature dict matching training column order
    raw = {
        "ph": ph, "Hardness": hardness, "Solids": solids,
        "Chloramines": chloramines, "Sulfate": sulfate,
        "Conductivity": conductivity, "Organic_carbon": organic_carbon,
        "Trihalomethanes": thm, "Turbidity": turbidity,
    }

    # Reconstruct engineered features
    from src.feature_engineering import calculate_wqi
    row = pd.Series(raw | {"Organic_carbon": organic_carbon,
                            "Turbidity": turbidity, "Trihalomethanes": thm})
    raw["WQI"]              = calculate_wqi(row)
    raw["ph_safe"]          = int(6.5 <= ph <= 8.5)
    raw["chloramine_x_ph"]  = chloramines * ph
    raw["log_Solids"]       = np.log1p(solids)
    raw["log_Turbidity"]    = np.log1p(turbidity)
    raw["hardness_per_tds"] = hardness / (solids + 1)
    raw["thm_sulfate_ratio"]= thm / (sulfate + 1)
    raw["cond_tds_ratio"]   = conductivity / (solids + 1)

    # Align to training feature order
    X = np.array([[raw.get(f, 0) for f in feature_names]])
    X_scaled = scaler.transform(X)

    proba      = model.predict_proba(X_scaled)[0]
    safe_prob  = float(proba[1])
    unsafe_prob= float(proba[0])
    prediction = int(model.predict(X_scaled)[0])
    confidence = safe_prob if prediction == 1 else unsafe_prob

    violations = who_violations(ph, solids, thm, sulfate)

    # ── Verdict banner ────────────────────────────────────────────────────
    if prediction == 1:
        vclass = "aq-result-safe";  icon = "✓"; title = "SAFE TO DRINK"
        c_safe = "#4ade80";   bar_cls = "aq-conf-fill-safe"
    else:
        vclass = "aq-result-unsafe"; icon = "✕"; title = "NOT SAFE"
        c_safe = "#f87171";   bar_cls = "aq-conf-fill-unsafe"

    bar_pct = int(confidence * 100)
    st.markdown(f"""
    <div class="{vclass}">
      <div class="aq-result-label" style="color:{c_safe}">prediction result</div>
      <div class="aq-result-verdict" style="color:{c_safe}">{icon}&nbsp; {title}</div>
      <div class="aq-conf-wrap">
        <div class="{bar_cls}" style="width:{bar_pct}%"></div>
      </div>
      <div class="aq-result-sub" style="color:{c_safe}">
        Confidence: {confidence*100:.1f}% · Stacking Ensemble · AUC {model_auc:.3f}
      </div>
    </div>""", unsafe_allow_html=True)

    # ── WHO parameter gauges ───────────────────────────────────────────────
    def gauge(val, lo, hi):
        pct = min(100, int(val / hi * 100)) if hi > 0 else 0
        if lo <= val <= hi: cls = "aq-gauge-fill-ok"
        elif val > hi * 1.2: cls = "aq-gauge-fill-bad"
        else: cls = "aq-gauge-fill-warn"
        return cls, pct

    ph_cls  = "aq-gauge-fill-ok" if 6.5 <= ph <= 8.5 else "aq-gauge-fill-bad"
    ph_pct  = int((ph / 14) * 100)
    tds_cls, tds_pct   = gauge(solids, 0, 500)
    thm_cls, thm_pct   = gauge(thm,    0, 80)
    sul_cls, sul_pct   = gauge(sulfate, 0, 250)

    st.markdown(f"""
    <div class="aq-gauge-grid">
      <div class="aq-gauge-box">
        <div class="aq-gauge-title">pH</div>
        <div class="aq-gauge-row">
          <div class="aq-gauge-num">{ph:.1f}</div>
          <div class="aq-gauge-track">
            <div class="{ph_cls}" style="width:{ph_pct}%"></div></div>
        </div>
        <div style="font-size:0.7rem;color:#3a5a7a;margin-top:2px">WHO: 6.5–8.5</div>
      </div>
      <div class="aq-gauge-box">
        <div class="aq-gauge-title">TDS (mg/L)</div>
        <div class="aq-gauge-row">
          <div class="aq-gauge-num">{solids:.0f}</div>
          <div class="aq-gauge-track">
            <div class="{tds_cls}" style="width:{tds_pct}%"></div></div>
        </div>
        <div style="font-size:0.7rem;color:#3a5a7a;margin-top:2px">WHO: ≤ 500</div>
      </div>
      <div class="aq-gauge-box">
        <div class="aq-gauge-title">Trihalomethanes (µg/L)</div>
        <div class="aq-gauge-row">
          <div class="aq-gauge-num">{thm:.1f}</div>
          <div class="aq-gauge-track">
            <div class="{thm_cls}" style="width:{thm_pct}%"></div></div>
        </div>
        <div style="font-size:0.7rem;color:#3a5a7a;margin-top:2px">WHO: ≤ 80</div>
      </div>
      <div class="aq-gauge-box">
        <div class="aq-gauge-title">Sulfate (mg/L)</div>
        <div class="aq-gauge-row">
          <div class="aq-gauge-num">{sulfate:.0f}</div>
          <div class="aq-gauge-track">
            <div class="{sul_cls}" style="width:{sul_pct}%"></div></div>
        </div>
        <div style="font-size:0.7rem;color:#3a5a7a;margin-top:2px">WHO: ≤ 250</div>
      </div>
    </div>""", unsafe_allow_html=True)

    # ── WHO violations ─────────────────────────────────────────────────────
    if violations:
        st.markdown("**WHO guideline violations:**")
        for v in violations:
            st.markdown(f'<div class="aq-violation">⚠ {v}</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="margin-top:0.8rem;padding:0.5rem 0.8rem;
             background:#0a1f12;border:1px solid #1a4428;border-radius:8px;
             font-size:0.82rem;color:#4ade80;">
          ✓ All monitored parameters within WHO guidelines
        </div>""", unsafe_allow_html=True)

    # ── Probability breakdown ──────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("Safe probability",   f"{safe_prob*100:.1f}%")
    c2.metric("Unsafe probability", f"{unsafe_prob*100:.1f}%")

    # ── SHAP waterfall (live) ──────────────────────────────────────────────
    with st.expander("🔍 Why this prediction? (SHAP explanation)"):
        try:
            import shap
            with st.spinner("Computing SHAP values…"):
                bg_sample = X_scaled  # single sample as background
                explainer = shap.KernelExplainer(
                    lambda x: model.predict_proba(x)[:, 1], bg_sample
                )
                sv = explainer(X_scaled)

                fig, ax = plt.subplots(figsize=(9, 4.5))
                fig.patch.set_facecolor("#111827")
                shap.plots.waterfall(sv[0], max_display=12, show=False)
                ax = plt.gca()
                ax.set_facecolor("#111827")
                ax.set_title("SHAP Waterfall — This Sample",
                             color="#e8f4fd", fontsize=11)
                st.pyplot(fig, use_container_width=True)
                plt.close()
        except Exception as e:
            st.info(f"SHAP explanation unavailable: {e}")

else:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;color:#2a3a4a;">
      <div style="font-size:3rem">💧</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.75rem;
           letter-spacing:0.15em;text-transform:uppercase;margin-top:0.5rem;">
        Adjust sliders and press Analyse
      </div>
    </div>""", unsafe_allow_html=True)


# ══ FOOTER ════════════════════════════════════════════════════════════════
st.markdown("""
<div class="aq-footer">
  AquaSense · Stacking Ensemble (RF + XGBoost + LightGBM + CatBoost)<br>
  For reference only — not a substitute for certified laboratory testing
</div>""", unsafe_allow_html=True)
