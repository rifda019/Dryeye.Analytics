import pandas as pd
import streamlit as st

from components.tables import data_grid
from components.theme import badge, card, html, esc, page_header, seg
from utils.bp import verify, with_bp_columns
from utils.data_loader import load_analytics, load_model, load_processed, load_raw
from utils.formatting import js_str, n

d = load_analytics()
m = d["meta"]
page_header("Dataset Explorer", "Telusuri dataset asli dan hasil preprocessing — cari, urutkan, filter kolom, pilih baris, dan unduh.",
            [badge(f"{n(m['total_rows'])} baris · {m['raw_columns']} kolom (asli) · {m['processed_columns'] + 1} kolom (preprocessed + fold, BP dipisah)", "sky", True)])

NUM = {'Age', 'Sleep duration', 'Sleep quality', 'Stress level', 'Heart rate', 'Daily steps', 'Physical activity', 'Height',
       'Weight', 'Average screen time', 'Systolic (skala 0–1)', 'Diastolic (skala 0–1)'}
TARGET = "Dry Eye Disease"

with card():
    c1, c2 = st.columns([1, 1.4])
    with c1:
        mode = seg("Sumber", {"raw": "Dataset Asli", "processed": "Hasil Preprocessing"}, "de_mode")
    with c2:
        tf = seg("Target", {"all": "Semua target", "pos": "Y / +1 (Dry Eye)", "neg": "N / −1 (No Dry Eye)"}, f"de_tf_{mode}")
    with st.spinner("Memuat dataset…"):
        df = load_raw() if mode == "raw" else load_processed()
        if mode == "processed":
            df = with_bp_columns(df, load_raw())   
    html(badge(f"{n(len(df))} baris", "primary") + badge(f"{df.shape[1]} kolom", "sky") +
         (badge("Fitur numerik: log1p + Min-Max · Y/N→1/0 · target ±1", "amber") if mode == "processed" else ""))
    if mode == "processed" and "Blood pressure (asli)" in df.columns:
        v = verify(load_raw(), load_processed(), load_model())
        st.caption("Blood pressure dibagi menjadi dua fitur: 'Systolic (hasil pisah)' & 'Diastolic (hasil pisah)' adalah angka sebelum/sesudah '/' pada "
                   "'Blood pressure (asli)'; kolom '(skala 0–1)' adalah nilai yang masuk ke model. "
                   + (f"Verifikasi ulang: {n(v['checked'])} nilai cocok, 0 selisih." if v["ok"] else f"Peringatan: {v['mismatch']} nilai tidak cocok."))

    rec = df.copy()
    rec.insert(0, "#", range(1, len(rec) + 1))
    if tf != "all":
        pos = rec[TARGET].isin(["Y", 1])
        rec = rec[pos] if tf == "pos" else rec[~pos]

    def tbadge(v):
        return "Positive · Dry Eye" if v in ("Y", 1, "1", "+1") else "Negative · No Dry Eye"

    display = {TARGET: tbadge}
    if mode == "processed":
        display.update({c: (lambda v: f"{float(v):.4f}") for c in NUM})
    sel = data_grid(rec, key=f"de_{mode}", filename="dry_eye_dataset_raw" if mode == "raw" else "dry_eye_dataset_preprocessed",
                    selectable=True, column_filters=True, display=display, sheet=mode, height=560)

if len(sel):
    r = sel.iloc[0]
    with st.expander(f"Detail baris #{r['#']}", expanded=True):
        cols = st.columns(2)
        for i, c in enumerate([c for c in df.columns if c in r.index]):
            v = r[c]
            vv = tbadge(v) if c == TARGET else (f"{v:.4f}" if isinstance(v, float) and not float(v).is_integer() else js_str(v))
            with cols[i % 2]:
                html(f'<div class="dy-kv"><span>{esc(c)}</span><b>{esc(vv)}</b></div>')
        if len(sel) > 1:
            st.caption(f"{len(sel)} baris dipilih; detail menampilkan baris pertama. Gunakan tombol 'Ekspor terpilih' untuk mengunduh semuanya.")

st.caption("Tips: pilih baris dengan kotak centang di sisi kiri tabel untuk melihat detail · pada panel 'Kolom & filter' gunakan operator angka "
           "seperti >30, <=5, atau rentang 20-40. Dataset asli tidak diubah; tampilan \"Hasil Preprocessing\" memuat data setelah pipeline Python "
           "(kolom cv_test_fold menunjukkan fold tempat baris menjadi data testing). Pemilihan baris berlaku per halaman tabel.")
