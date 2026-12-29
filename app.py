import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os
from datetime import datetime

# ==============================================================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="Stroke Outcome Predictor | NIHSS 7 & mRS 90",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Global Background & Font */
    .stApp {
        background-color: #F4F7FC;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Banner */
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
    }
    .main-header h1 {
        color: white;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Card Container */
    .card {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        border: 1px solid #E2E8F0;
        margin-bottom: 1.2rem;
    }
    .card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #F1F5F9;
    }

    /* Result Badges */
    .result-box-good {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border-left: 6px solid #10B981;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .result-box-bad {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border-left: 6px solid #EF4444;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .result-label {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .result-value-good {
        font-size: 1.8rem;
        font-weight: 800;
        color: #065F46;
        margin: 0.2rem 0;
    }
    .result-value-bad {
        font-size: 1.8rem;
        font-weight: 800;
        color: #991B1B;
        margin: 0.2rem 0;
    }

    /* Progress Bar Label */
    .prob-row {
        display: flex;
        justify-content: space-between;
        font-weight: 600;
        font-size: 0.92rem;
        margin-bottom: 4px;
        margin-top: 10px;
    }
    .prob-track {
        width: 100%;
        height: 14px;
        background-color: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill-good {
        height: 100%;
        background: linear-gradient(90deg, #10B981, #059669);
        border-radius: 999px;
    }
    .prob-fill-bad {
        height: 100%;
        background: linear-gradient(90deg, #F87171, #DC2626);
        border-radius: 999px;
    }

    /* Custom Button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: white;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        border: none;
        width: 100%;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. FUNGSI LOAD & EKSTRAKSI MODEL (.pkl)
# ==============================================================================
@st.cache_resource
def load_raw_file(filepath):
    if not os.path.exists(filepath):
        return None
    try:
        return joblib.load(filepath)
    except Exception:
        with open(filepath, "rb") as f:
            return pickle.load(f)

def extract_model(obj):
    """Mengekstrak objek model jika file .pkl berupa dict atau tuple/list."""
    if obj is None:
        return None, None
    if hasattr(obj, "predict"):
        return obj, None
    if isinstance(obj, dict):
        for key in ["model", "best_model", "pipeline", "estimator", "clf"]:
            if key in obj and hasattr(obj[key], "predict"):
                return obj[key], obj
        for v in obj.values():
            if hasattr(v, "predict"):
                return v, obj
        return None, obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if hasattr(item, "predict"):
                return item, obj
        return None, obj
    return None, obj

raw_nihss7 = load_raw_file("best_model_NIHSS7.pkl")
model_nihss7, meta_nihss7 = extract_model(raw_nihss7)

raw_mrs90 = load_raw_file("best_model_mRS90_dr ika.pkl")
model_mrs90, meta_mrs90 = extract_model(raw_mrs90)

# ==============================================================================
# 3. INISIALISASI SESSION STATE
# ==============================================================================
if "nihss7_done" not in st.session_state:
    st.session_state.nihss7_done = False
if "nihss7_pred" not in st.session_state:
    st.session_state.nihss7_pred = None
if "nihss7_prob_good" not in st.session_state:
    st.session_state.nihss7_prob_good = 0.0
if "nihss7_prob_bad" not in st.session_state:
    st.session_state.nihss7_prob_bad = 0.0
if "mrs90_done" not in st.session_state:
    st.session_state.mrs90_done = False
if "mrs90_pred" not in st.session_state:
    st.session_state.mrs90_pred = None
if "mrs90_prob_good" not in st.session_state:
    st.session_state.mrs90_prob_good = 0.0
if "mrs90_prob_bad" not in st.session_state:
    st.session_state.mrs90_prob_bad = 0.0
if "history" not in st.session_state:
    st.session_state.history = []

def render_probability_result(title, pred_class, prob_good, prob_bad):
    is_good = (pred_class == 0)
    box_class = "result-box-good" if is_good else "result-box-bad"
    val_class = "result-value-good" if is_good else "result-value-bad"
    label_text = "GOOD OUTCOME" if is_good else "BAD OUTCOME"
    desc_text = (
        "Pasien diprediksi memiliki luaran klinis yang baik."
        if is_good
        else "Pasien memiliki risiko luaran klinis yang buruk, pertimbangkan pemantauan intensif."
    )

    st.markdown(f"""
    <div class="{box_class}">
        <div class="result-label">{title}</div>
        <div class="{val_class}">{label_text}</div>
        <div style="font-size: 0.9rem; color: #334155;">{desc_text}</div>
    </div>

    <div class="prob-row">
        <span style="color:#065F46;">Good Outcome (0)</span>
        <span style="color:#065F46;">{prob_good:.1f}%</span>
    </div>
    <div class="prob-track">
        <div class="prob-fill-good" style="width: {prob_good}%;"></div>
    </div>

    <div class="prob-row">
        <span style="color:#991B1B;">Bad Outcome (1)</span>
        <span style="color:#991B1B;">{prob_bad:.1f}%</span>
    </div>
    <div class="prob-track">
        <div class="prob-fill-bad" style="width: {prob_bad}%;"></div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 4. SIDEBAR & STATUS MODEL
# ==============================================================================
with st.sidebar:
    st.markdown("### 🏥 Panel Kontrol")
    st.caption("Stroke Outcome Triage System")
    st.divider()

    st.markdown("**Status File Model:**")
    if model_nihss7 is not None:
        st.success("✅ `best_model_NIHSS7.pkl` siap")
    elif raw_nihss7 is not None:
        st.warning(f"⚠️ `best_model_NIHSS7.pkl` dimuat ({type(raw_nihss7).__name__}), tapi `.predict()` tidak ditemukan")
        if isinstance(raw_nihss7, dict):
            st.caption(f"Keys: {list(raw_nihss7.keys())}")
    else:
        st.error("❌ `best_model_NIHSS7.pkl` tidak ditemukan")

    if model_mrs90 is not None:
        st.success("✅ `best_model_mRS90_dr ika.pkl` siap")
    elif raw_mrs90 is not None:
        st.warning(f"⚠️ `best_model_mRS90_dr ika.pkl` dimuat ({type(raw_mrs90).__name__}), tapi `.predict()` tidak ditemukan")
        if isinstance(raw_mrs90, dict):
            st.caption(f"Keys: {list(raw_mrs90.keys())}")
    else:
        st.error("❌ `best_model_mRS90_dr ika.pkl` tidak ditemukan")

    st.divider()
    st.markdown("**Alur Prediksi:**")
    st.markdown(f"1. **NIHSS 7 Hari:** {'✅ Selesai' if st.session_state.nihss7_done else '⏳ Menunggu Input'}")
    st.markdown(f"2. **mRS 90 Hari:** {'✅ Selesai' if st.session_state.mrs90_done else ('🔓 Siap Diisi' if st.session_state.nihss7_done else '🔒 Terkunci')}")
    st.markdown(f"3. **Total Riwayat:** `{len(st.session_state.history)}` data")

    st.divider()
    if st.button("🔄 Reset Form Input"):
        st.session_state.nihss7_done = False
        st.session_state.mrs90_done = False
        st.rerun()

# ==============================================================================
# 5. HEADER UTAMA
# ==============================================================================
st.markdown("""
<div class="main-header">
    <h1>🧠 Stroke Clinical Outcome Predictor</h1>
    <p>Sistem Prediksi Bertahap Berbasis Machine Learning: <b>NIHSS 7 Hari</b> → <b>mRS 90 Hari</b></p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 6. TAHAP 1: PREDIKSI NIHSS 7 HARI
# ==============================================================================
col_input1, col_result1 = st.columns([1.3, 1], gap="large")

with col_input1:
    st.markdown('<div class="card"><div class="card-title">📋 Tahap 1: Input Variabel NIHSS 7 Hari</div>', unsafe_allow_html=True)

    patient_id = st.text_input(
        "ID / Inisial Pasien (Opsional, untuk pencatatan riwayat CSV)",
        placeholder="Contoh: P001 atau Tn. A"
    )

    c1, c2 = st.columns(2)
    with c1:
        jk_coding = st.selectbox(
            "Jenis Kelamin (`JK_coding`)",
            options=[0, 1],
            format_func=lambda x: "Perempuan (0)" if x == 0 else "Laki-laki (1)"
        )
        merokok_coding = st.selectbox(
            "Riwayat Merokok (`Merokok_coding`)",
            options=[0, 1],
            format_func=lambda x: "Tidak Merokok (0)" if x == 0 else "Merokok (1)"
        )
        tds_coding = st.selectbox(
            "Tekanan Darah Sistolik (`TDS_coding`)",
            options=[0, 1],
            format_func=lambda x: "Normal / Kode 0" if x == 0 else "Tinggi / Hipertensi (Kode 1)"
        )
        gds_coding = st.selectbox(
            "Gula Darah Sewaktu (`GDS_coding`)",
            options=[0, 1],
            format_func=lambda x: "Normal / Kode 0" if x == 0 else "Tinggi / Hiperglikemia (Kode 1)"
        )
        arkus_coding = st.selectbox(
            "Arkus Kornea (`ArkusKornea_coding`)",
            options=[0, 1],
            format_func=lambda x: "Tidak Ada (0)" if x == 0 else "Ada (1)"
        )

    with c2:
        ddimer_coding = st.selectbox(
            "D-Dimer (`DDimer_coding`)",
            options=[0, 1],
            format_func=lambda x: "Normal (0)" if x == 0 else "Meningkat (1)"
        )
        fib_coding = st.selectbox(
            "Hiperfibrinogenemia (`Hiperfibrinogenemia_coding`)",
            options=[0, 1],
            format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)"
        )
        albumin_coding = st.selectbox(
            "Albumin (`Albumin_coding`)",
            options=[0, 1],
            format_func=lambda x: "Normal (0)" if x == 0 else "Hipoalbuminemia (1)"
        )
        aspects_coding = st.selectbox(
            "ASPECTS Score (`ASPECTS_coding`)",
            options=[0, 1],
            format_func=lambda x: "Baik / Kode 0" if x == 0 else "Buruk / Kode 1"
        )
        nihss24_coding = st.selectbox(
            "NIHSS 24 Jam Pertama (`NIHSS24_coding`)",
            options=[0, 1],
            format_func=lambda x: "Ringan / Good (0)" if x == 0 else "Sedang–Berat / Bad (1)"
        )

    btn_diag1 = st.button("🩺 Diagnosis NIHSS 7 Hari", key="btn_nihss7")
    st.markdown('</div>', unsafe_allow_html=True)

    if btn_diag1:
        if model_nihss7 is None:
            st.error(
                f"Objek model `best_model_NIHSS7.pkl` tidak valid atau tidak memiliki fungsi `.predict()`. "
                f"Tipe terdeteksi: `{type(raw_nihss7).__name__}`"
            )
            if isinstance(raw_nihss7, dict):
                st.write("Keys di dalam file `.pkl`:", list(raw_nihss7.keys()))
        else:
            input_nihss7 = pd.DataFrame([{
                'JK_coding': jk_coding,
                'Merokok_coding': merokok_coding,
                'TDS_coding': tds_coding,
                'GDS_coding': gds_coding,
                'ArkusKornea_coding': arkus_coding,
                'DDimer_coding': ddimer_coding,
                'Hiperfibrinogenemia_coding': fib_coding,
                'Albumin_coding': albumin_coding,
                'ASPECTS_coding': aspects_coding,
                'NIHSS24_coding': nihss24_coding
            }])

            try:
                pred = int(model_nihss7.predict(input_nihss7)[0])
                if hasattr(model_nihss7, "predict_proba"):
                    probs = model_nihss7.predict_proba(input_nihss7)[0]
                    prob_good = float(probs[0]) * 100
                    prob_bad = float(probs[1]) * 100
                else:
                    prob_good = 100.0 if pred == 0 else 0.0
                    prob_bad = 100.0 - prob_good

                st.session_state.nihss7_done = True
                st.session_state.nihss7_pred = pred
                st.session_state.nihss7_prob_good = prob_good
                st.session_state.nihss7_prob_bad = prob_bad
                st.session_state.mrs90_done = False

                # Simpan ke Riwayat Diagnosis
                st.session_state.history.append({
                    "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "ID_Pasien": patient_id.strip() if patient_id.strip() else "-",
                    "Tahap": "NIHSS 7 Hari",
                    "Hasil_Prediksi": "Good Outcome (0)" if pred == 0 else "Bad Outcome (1)",
                    "Prob_Good (%)": round(prob_good, 2),
                    "Prob_Bad (%)": round(prob_bad, 2),
                    "JK_coding": jk_coding,
                    "Merokok_coding": merokok_coding,
                    "TDS_coding": tds_coding,
                    "GDS_coding": gds_coding,
                    "ArkusKornea_coding": arkus_coding,
                    "DDimer_coding": ddimer_coding,
                    "Hiperfibrinogenemia_coding": fib_coding,
                    "Albumin_coding": albumin_coding,
                    "ASPECTS_coding": aspects_coding,
                    "NIHSS24_coding": nihss24_coding
                })
            except Exception as e:
                st.error(f"Terjadi kesalahan saat prediksi NIHSS 7 Hari: {e}")

with col_result1:
    st.markdown('<div class="card"><div class="card-title">📊 Hasil Diagnosis NIHSS 7 Hari</div>', unsafe_allow_html=True)
    if st.session_state.nihss7_done:
        render_probability_result(
            "Prediksi NIHSS 7 Hari",
            st.session_state.nihss7_pred,
            st.session_state.nihss7_prob_good,
            st.session_state.nihss7_prob_bad
        )
        st.info("ℹ️ Hasil `NIHSS7_coding` otomatis diteruskan ke **Tahap 2 (Prediksi mRS 90 Hari)** di bawah.")
    else:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; color: #64748B;">
            <div style="font-size: 2.5rem;">🩺</div>
            <p style="margin-top:0.5rem;">Lengkapi variabel di sebelah kiri lalu klik <b>Diagnosis NIHSS 7 Hari</b> untuk melihat persentase outcome.</p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# 7. TAHAP 2: PREDIKSI mRS 90 HARI (MENGAMBIL OUTPUT NIHSS 7 SECARA OTOMATIS)
# ==============================================================================
if st.session_state.nihss7_done:
    st.divider()
    col_input2, col_result2 = st.columns([1.3, 1], gap="large")

    with col_input2:
        st.markdown('<div class="card"><div class="card-title">📋 Tahap 2: Input Variabel mRS 90 Hari</div>', unsafe_allow_html=True)

        auto_nihss7 = st.session_state.nihss7_pred
        st.success(
            f"**Otomatis dari Tahap 1 (`NIHSS7_coding`):** "
            f"{'Good Outcome (0)' if auto_nihss7 == 0 else 'Bad Outcome (1)'} "
            f"(Good: {st.session_state.nihss7_prob_good:.1f}% | Bad: {st.session_state.nihss7_prob_bad:.1f}%)"
        )

        d1, d2 = st.columns(2)
        with d1:
            usia_coding = st.selectbox(
                "Usia (`Usia_codingNEW`)",
                options=[0, 1],
                format_func=lambda x: "≤ 60 Tahun / Kode 0" if x == 0 else "> 60 Tahun / Kode 1",
                key="mrs_usia"
            )
            ht_coding = st.selectbox(
                "Hipertensi (`HT_coding`)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                key="mrs_ht"
            )
            dm_coding = st.selectbox(
                "Diabetes Mellitus (`DM_coding`)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                key="mrs_dm"
            )
            riw_stroke_coding = st.selectbox(
                "Riwayat Stroke (`RiwStroke_coding`)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                key="mrs_riw"
            )
        with d2:
            hba1c_coding = st.selectbox(
                "HbA1c (`HbA1c_coding`)",
                options=[0, 1],
                format_func=lambda x: "Normal (0)" if x == 0 else "Tinggi (1)",
                key="mrs_hba1c"
            )
            ldl_coding = st.selectbox(
                "LDL (`LDL_coding`)",
                options=[0, 1],
                format_func=lambda x: "Normal (0)" if x == 0 else "Tinggi (1)",
                key="mrs_ldl"
            )
            reperfusi_coding = st.selectbox(
                "Tatalaksana Reperfusi (`Reperfusi_coding`)",
                options=[0, 1],
                format_func=lambda x: "Tidak / Kode 0" if x == 0 else "Ya / Kode 1",
                key="mrs_reperfusi"
            )
            aspects_mrs = st.selectbox(
                "ASPECTS Score (`ASPECTS_coding`)",
                options=[0, 1],
                index=aspects_coding,
                format_func=lambda x: "Baik / Kode 0" if x == 0 else "Buruk / Kode 1",
                key="mrs_aspects"
            )

        btn_diag2 = st.button("🩺 Diagnosis mRS 90 Hari", key="btn_mrs90")
        st.markdown('</div>', unsafe_allow_html=True)

        if btn_diag2:
            if model_mrs90 is None:
                st.error(
                    f"Objek model `best_model_mRS90_dr ika.pkl` tidak valid atau tidak memiliki fungsi `.predict()`. "
                    f"Tipe terdeteksi: `{type(raw_mrs90).__name__}`"
                )
                if isinstance(raw_mrs90, dict):
                    st.write("Keys di dalam file `.pkl`:", list(raw_mrs90.keys()))
            else:
                all_candidate_features = {
                    'Usia_codingNEW': usia_coding,
                    'JK_coding': jk_coding,
                    'HT_coding': ht_coding,
                    'DM_coding': dm_coding,
                    'Merokok_coding': merokok_coding,
                    'RiwStroke_coding': riw_stroke_coding,
                    'ArkusKornea_coding': arkus_coding,
                    'TDS_coding': tds_coding,
                    'GDS_coding': gds_coding,
                    'HbA1c_coding': hba1c_coding,
                    'Hiperfibrinogenemia_coding': fib_coding,
                    'DDimer_coding': ddimer_coding,
                    'Albumin_coding': albumin_coding,
                    'LDL_coding': ldl_coding,
                    'ASPECTS_coding': aspects_mrs,
                    'Reperfusi_coding': reperfusi_coding,
                    'NIHSS24_coding': nihss24_coding,
                    'NIHSS7_coding': auto_nihss7
                }

                if hasattr(model_mrs90, "feature_names_in_"):
                    expected_cols = list(model_mrs90.feature_names_in_)
                    row_data = {col: all_candidate_features.get(col, 0) for col in expected_cols}
                    input_mrs90 = pd.DataFrame([row_data])[expected_cols]
                else:
                    input_mrs90 = pd.DataFrame([{
                        'Usia_codingNEW': usia_coding,
                        'HT_coding': ht_coding,
                        'DM_coding': dm_coding,
                        'RiwStroke_coding': riw_stroke_coding,
                        'HbA1c_coding': hba1c_coding,
                        'LDL_coding': ldl_coding,
                        'Reperfusi_coding': reperfusi_coding,
                        'ASPECTS_coding': aspects_mrs,
                        'NIHSS7_coding': auto_nihss7
                    }])

                try:
                    pred2 = int(model_mrs90.predict(input_mrs90)[0])
                    if hasattr(model_mrs90, "predict_proba"):
                        probs2 = model_mrs90.predict_proba(input_mrs90)[0]
                        prob_good2 = float(probs2[0]) * 100
                        prob_bad2 = float(probs2[1]) * 100
                    else:
                        prob_good2 = 100.0 if pred2 == 0 else 0.0
                        prob_bad2 = 100.0 - prob_good2

                    st.session_state.mrs90_done = True
                    st.session_state.mrs90_pred = pred2
                    st.session_state.mrs90_prob_good = prob_good2
                    st.session_state.mrs90_prob_bad = prob_bad2

                    # Simpan ke Riwayat Diagnosis
                    record = {
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "ID_Pasien": patient_id.strip() if patient_id.strip() else "-",
                        "Tahap": "mRS 90 Hari",
                        "Hasil_Prediksi": "Good Outcome (0)" if pred2 == 0 else "Bad Outcome (1)",
                        "Prob_Good (%)": round(prob_good2, 2),
                        "Prob_Bad (%)": round(prob_bad2, 2),
                        "NIHSS7_coding": auto_nihss7
                    }
                    # Sertakan seluruh input fitur yang dipakai model mRS90
                    for col in input_mrs90.columns:
                        record[col] = input_mrs90[col].iloc[0]

                    st.session_state.history.append(record)
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat prediksi mRS 90 hari: {e}")

    with col_result2:
        st.markdown('<div class="card"><div class="card-title">📊 Hasil Diagnosis mRS 90 Hari</div>', unsafe_allow_html=True)
        if st.session_state.mrs90_done:
            render_probability_result(
                "Prediksi mRS 90 Hari",
                st.session_state.mrs90_pred,
                st.session_state.mrs90_prob_good,
                st.session_state.mrs90_prob_bad
            )
        else:
            st.markdown("""
            <div style="text-align:center; padding: 3rem 1rem; color: #64748B;">
                <div style="font-size: 2.5rem;">📈</div>
                <p style="margin-top:0.5rem;">Lengkapi variabel Tahap 2 lalu klik <b>Diagnosis mRS 90 Hari</b>.</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# 8. RIWAYAT DIAGNOSIS & DOWNLOAD CSV
# ==============================================================================
st.divider()
st.markdown('<div class="card"><div class="card-title">🗂️ Riwayat Diagnosis & Ekspor CSV</div>', unsafe_allow_html=True)

if len(st.session_state.history) > 0:
    history_df = pd.DataFrame(st.session_state.history)
    # Tampilkan data terbaru di paling atas
    st.dataframe(
        history_df.iloc[::-1].reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")
    col_dl, col_clear = st.columns([2, 1])
    with col_dl:
        st.download_button(
            label="📥 Download History (CSV)",
            data=csv_data,
            file_name=f"riwayat_diagnosis_stroke_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_clear:
        if st.button("🗑️ Hapus Riwayat", key="btn_clear_history"):
            st.session_state.history = []
            st.rerun()
else:
    st.info("Belum ada riwayat diagnosis. Klik **Diagnosis NIHSS 7 Hari** atau **Diagnosis mRS 90 Hari** untuk mulai mencatat riwayat.")

st.markdown('</div>', unsafe_allow_html=True)
