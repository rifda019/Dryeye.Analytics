import streamlit as st

from components.theme import badge, callout, card, esc, html, kv_list, page_header, section_icon, section_title
from utils.data_loader import load_analytics

d = load_analytics()
m = d["model"]
page_header("About System", "Metodologi, konfigurasi, dan transparansi hasil perhitungan")

c1, c2 = st.columns(2)
with c1, card():
    section_icon("monitor", "DryEye Analytics", "Machine Learning Research Dashboard")
    st.markdown(f"Dashboard interaktif untuk menelusuri dataset Dry Eye Disease ({d['meta']['total_rows']:,} sampel, {d['meta']['raw_columns']} kolom), tahap preprocessing, "
                "analisis statistik, serta hasil klasifikasi AdaBoost dengan Decision Stump dan 5-Fold Cross Validation. Seluruh angka dihitung oleh skrip Python "
                "`ml/run_pipeline.py` dari file Excel asli dan disimpan ke `data/*.json`; antarmuka hanya membaca dan menampilkannya.")
    html(badge("Python + Streamlit", "primary") + badge("Plotly", "sky") + badge("Pandas / NumPy", "mint") + badge("scikit-learn (pipeline)", "rose"))
with c2, card():
    section_icon("file", "Konfigurasi Model & Pipeline")
    kv_list([("Algoritma", f"{m['algorithm']} ({m['sklearn_algorithm']})"), ("Weak learner", f"{m['weak_learner']}, max_depth = {m['max_depth']}"),
             ("n_estimators", m["n_estimators"]), ("learning_rate", m["learning_rate"]), ("random_state", m["random_state"]), ("Validasi", m["cv"]),
             ("Balancing", m["balancing"]), ("scikit-learn", m["sklearn_version"]), ("imbalanced-learn", m["imblearn_version"]), ("Dihasilkan", d["meta"]["generated_at"])])

st.markdown("#### Metodologi")
with st.expander("Alur preprocessing — Dijalankan pada seluruh dataset sebelum model", expanded=True):
    st.markdown("1. Target Y/N → +1/−1.\n2. Blood pressure → Systolic & Diastolic.\n3. Fitur biner Y/N → 1/0; Gender M/F → 1/0.\n"
                "4. Missing value: dicek (strategi median/modus bila ada; dataset ini tidak memiliki missing value).\n"
                "5. Outlier: IQR 1.5× dengan clipping (tidak ada outlier pada dataset ini).\n6. Log1p pada 12 fitur numerik, lalu Min-Max Scaling ke [0, 1].")
with st.expander("Evaluasi & pencegahan data leakage"):
    st.write(f"Stratified 5-Fold (shuffle, random_state=42). Di setiap fold, SMOTE dan AdaBoost hanya melihat data training; data testing tidak di-oversample. "
             f"Metrik gabungan dihitung dari prediksi out-of-fold seluruh {d['meta']['total_rows']:,} sampel. Catatan jujur: batas IQR, parameter log1p, dan Min-Max "
             "dihitung pada seluruh dataset (bukan per fold) — untuk model berbasis pohon pengaruhnya sangat kecil karena transformasi monoton dan tidak ada outlier.")
with st.expander("Feature importance & decision stump"):
    st.write(d["feature_importance"]["config"])
with st.expander("Statistik"):
    st.write(f"Korelasi Pearson dan Spearman (scipy) pada fitur numerik, fitur biner ter-encode, dan target; signifikan bila p < {d['correlation']['alpha']}. "
             "Asosiasi kategorikal dengan chi-square dan Cramér's V. Seluruh data dihitung dari file asli.")

with card():
    section_icon("terminal", "Menjalankan ulang pipeline")
    st.code("pip install -r ml/requirements.txt\npython ml/run_pipeline.py   # menulis data/{raw,processed,analytics,model}.json\nstreamlit run app.py", language="bash")
callout("mint", "Transparansi", "Tidak ada data dummy atau angka simulasi pada dashboard ini. Jika file hasil perhitungan hilang, dashboard menampilkan pesan error — bukan angka palsu.", icon_name="shield")
