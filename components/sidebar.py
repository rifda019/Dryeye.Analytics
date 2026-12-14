"""Sidebar: logo, pencarian halaman (padanan Ctrl+K), sumber data (unggah file), status sistem, unduh hasil JSON."""
from __future__ import annotations

import streamlit as st

from components.helpers import to_json_bytes
from components.theme import esc, html
from utils import upload as U
from utils.formatting import n, pct

# (file, label, subtitle, ikon Material, url) - urutan & nama mengikuti src/lib/nav.ts
NAV = [
    ("views/overview.py", "Overview Dashboard", "Interactive data analysis and machine learning evaluation", "dashboard", "overview", "home"),
    ("views/dataset_explorer.py", "Dataset Explorer", "Telusuri, cari, filter, dan unduh dataset Dry Eye Disease", "table_view", "dataset", "table"),
    ("views/data_profiling.py", "Data Profiling", "Struktur, tipe data, missing value, dan kualitas dataset", "fact_check", "profiling", "search"),
    ("views/data_visualization.py", "Data Visualization", "Distribusi, korelasi, signifikansi, asosiasi, dan agregasi", "bar_chart", "visualization", "chart"),
    ("views/preprocessing.py", "Data Preprocessing", "Pipeline preprocessing langkah demi langkah dari data mentah", "tune", "preprocessing", "flask"),
    ("views/smote.py", "SMOTE & Data Balancing", "Penyeimbangan kelas target dengan Synthetic Minority Over-sampling", "balance", "smote", "scale"),
    ("views/training.py", "AdaBoost Training", "Decision Stump as Weak Learner", "model_training", "training", "cpu"),
    ("views/cross_validation.py", "Cross Validation", "Stratified 5-Fold Cross Validation", "sync", "cross-validation", "repeat"),
    ("views/evaluation.py", "Model Evaluation", "Confusion matrix, metrik klasifikasi, dan analisis prediksi", "analytics", "evaluation", "target"),
    ("views/decision_stump.py", "Decision Stump", "Visualisasi pohon keputusan dari model AdaBoost aktual", "account_tree", "decision-stump", "tree"),
    ("views/feature_importance.py", "Feature Importance", "Peringkat kontribusi fitur pada model AdaBoost", "leaderboard", "feature-importance", "trophy"),
    ("views/prediction.py", "Dry Eye Prediction", "Input data pasien untuk memprediksi Dry Eye Disease dengan model AdaBoost", "health_and_safety", "predict", "pulse"),
    ("views/about.py", "About System", "Metodologi, konfigurasi, dan transparansi sistem", "info", "about", "info"),
]
GROUPS = {"Ringkasan": range(0, 3), "Analisis Data": range(3, 6), "Model & Evaluasi": range(6, 11), "Aplikasi": range(11, 13)}
_KEEP = ("upl_", "custom_", "upload_", "nav_", "dl_")


def icon_of(file: str) -> str:
    """Nama ikon SVG untuk halaman (dipakai di header)."""
    return next(x[5] for x in NAV if x[0] == file)


def build_pages() -> dict:
    def page(i):
        x = NAV[i]
        ic = f":material/{x[3]}:"
        if i == 0:  # halaman default tidak boleh memiliki url_path khusus
            return st.Page(x[0], title=x[1], icon=ic, default=True)
        return st.Page(x[0], title=x[1], icon=ic, url_path=x[4])

    return {g: [page(i) for i in idx] for g, idx in GROUPS.items()}


def _clear_page_state() -> None:
    for k in [k for k in st.session_state.keys() if not str(k).startswith(_KEEP)]:
        del st.session_state[k]


def _reset_source() -> None:
    ss = st.session_state
    _clear_page_state()
    for k in ("custom_data", "custom_sig", "upload_error", "upload_warn"):
        ss.pop(k, None)
    ss["upl_gen"] = ss.get("upl_gen", 0) + 1


def source_panel() -> None:
    """Unggah dataset dari komputer -> validasi -> jalankan pipeline -> ganti seluruh isi dashboard."""
    ss = st.session_state
    ss.setdefault("upl_gen", 0)
    cd = ss.get("custom_data")
    with st.sidebar:
        st.divider()
        if cd:
            html(f'<div class="dy-src up"><b>Sumber data</b>Dataset unggahan: {esc(cd["name"])}<br>'
                 f'{n(len(cd["raw"]))} baris &middot; {cd["raw"].shape[1]} kolom</div>')
        else:
            html('<div class="dy-src"><b>Sumber data</b>Dataset bawaan (Dry_Eye_Dataset.xlsx)</div>')
        up = st.file_uploader("Unggah dataset dari komputer", type=["xlsx", "xls", "csv"], key=f"upl_{ss.upl_gen}",
                              help="Format .xlsx / .xls / .csv dengan 25 fitur + 1 target 'Dry Eye Disease' (nama kolom sama dengan dataset bawaan). "
                                   "Seluruh perhitungan dijalankan ulang dari file ini.")
        if up is not None:
            data = up.getvalue()
            sig = U.signature(up.name, data)
            if ss.get("custom_sig") != sig:
                ss.custom_sig = sig
                ss.pop("upload_error", None)
                ss.pop("upload_warn", None)
                try:
                    df, warns = U.validate(U.read_table(up.name, data))
                    with st.status("Menjalankan pipeline (±1–3 menit)…", expanded=True) as status:
                        res = U.run_pipeline(df, up.name, progress=lambda m: status.write(m))
                        status.update(label="Pipeline selesai", state="complete", expanded=False)
                    _clear_page_state_keep_source()
                    ss.custom_data = res
                    ss.upload_warn = warns
                    st.rerun()
                except U.UploadError as e:
                    ss.upload_error = e.problems
                except Exception as e:  # noqa: BLE001
                    ss.upload_error = [f"Pipeline gagal dijalankan: {type(e).__name__}: {e}"]
        for msg in ss.get("upload_error", []):
            st.error(msg, icon=":material/error:")
        for msg in ss.get("upload_warn", []):
            st.warning(msg, icon=":material/warning:")
        if ss.get("custom_data") and not ss.get("upload_error"):
            st.success("Dashboard memakai dataset unggahan Anda.", icon=":material/check_circle:")
        if ss.get("custom_data") or ss.get("upload_error"):
            st.button("Kembali ke data bawaan", icon=":material/restart_alt:", on_click=_reset_source, key="dl_reset_src")
        st.download_button("Template dataset (.xlsx)", U.TEMPLATE_XLSX.read_bytes(), file_name="Dry_Eye_Dataset_template.xlsx",
                           icon=":material/download:", key="dl_template",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def _clear_page_state_keep_source() -> None:
    _clear_page_state()


def render_sidebar(data: dict) -> None:
    m = data["meta"]
    with st.sidebar:
        st.divider()
        q = st.text_input("Cari halaman", key="nav_search", placeholder="Ketik nama halaman…", icon=":material/search:")
        if q.strip():
            res = [x for x in NAV if q.lower() in (x[1] + x[2]).lower()]
            if not res:
                st.caption("Tidak ada halaman yang cocok.")
            for x in res[:6]:
                st.page_link(x[0], label=x[1], icon=f":material/{x[3]}:")
        with st.expander("Status sistem", expanded=False):
            st.success(f"Dataset dimuat: {n(m['total_rows'])} baris · {m['raw_columns']} kolom", icon=":material/check_circle:")
            st.success(f"Pipeline ML selesai · rata-rata akurasi {pct(data['cv']['summary']['mean_accuracy'])}", icon=":material/check_circle:")
            st.info(f"Dihasilkan: {m['generated_at']}", icon=":material/info:")
        st.download_button("Unduh seluruh hasil (JSON)", to_json_bytes(data), file_name="dryeye_analytics_results.json",
                           mime="application/json", key="dl_all_json", icon=":material/download:")
        st.caption("Peneliti · Dry Eye Disease · AdaBoost")
