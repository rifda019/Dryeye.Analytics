import streamlit as st

from components.charts import bars, donut, show
from components.tables import data_grid
from components.theme import C, badge, callout, card, esc, html, kpi_row, page_header, section_title
from utils.data_loader import load_analytics
from utils.feature_summary import summarize
from utils.formatting import n, pct_raw

d = load_analytics()
m, p = d["meta"], d["profiling"]
page_header("Data Profiling", "Informasi awal dataset: struktur, tipe data, kualitas, dan kelengkapan (dihitung dari file Excel asli).")

kpi_row([
    dict(label="Jumlah Baris", value=n(m["total_rows"]), hint="Dataset dimensions", tone="primary", icon="ruler"),
    dict(label="Jumlah Kolom", value=str(m["raw_columns"]), hint=f"{n(m['total_rows'])} × {m['raw_columns']}", tone="sky", icon="grid"),
    dict(label="Unique Rows", value=n(m["total_rows"] - m["duplicates"]), hint=f"{m['duplicates']} duplikat", tone="mint", icon="dna"),
    dict(label="Completeness", value=f"{m['completeness']:.2f}%", hint=f"{m['missing_values']} missing value", tone="amber", icon="check"),
])

fs = summarize(d)
num_raw, cat_raw = fs["numeric"], fs["categorical"]
low_card = sum(1 for x in p if x["unique"] <= 2 and x["role"] != "Target")
bp = next((x for x in p if x["feature"] == "Blood pressure"), None)

def insight(tone, icon, title, body):
    callout(tone, title, body, icon_name=icon)

c1, c2, c3 = st.columns(3)
with c1:
    insight("mint", "check", "Kualitas data",
            ("Seluruh sel terisi — tidak ditemukan missing value " if m["missing_values"] == 0 else f"Ditemukan {m['missing_values']} missing value ")
            + f"dan {m['duplicates']} baris duplikat. Dataset siap diproses tanpa imputasi.")
with c2:
    insight("primary", "type", "Komposisi tipe fitur",
            f"{fs['features']} fitur + {fs['target']} target: {num_raw} fitur numerik dan {cat_raw} fitur kategorikal. {low_card} fitur adalah biner (2 nilai unik)"
            + (f'; "Blood pressure" berformat teks "sistolik/diastolik" ({bp["unique"]} nilai unik) sehingga perlu dipisah.' if bp else "."))
with c3:
    insight("amber", "alert", "Ketidakseimbangan target",
            f"Kelas Y = {m['target_y'] / m['total_rows'] * 100:.1f}% dan N = {m['target_n'] / m['total_rows'] * 100:.1f}% "
            f"(rasio {m['target_y'] / m['target_n']:.2f}:1). Penyeimbangan dengan SMOTE diterapkan pada data training.")

c1, c2, c3 = st.columns(3)
with c1:
    with card("Feature Type Distribution", "Tipe atribut pada dataset asli"):
        show(donut([dict(name="Numerical", value=num_raw, color=C["sky"]), dict(name="Categorical", value=cat_raw, color=C["violet"])],
                   str(fs["features"]), "fitur", 240), "pf_type")
with c2:
    with card("Dataset Completeness", "Terisi vs missing"):
        show(donut([dict(name="Terisi", value=m["total_rows"] * m["raw_columns"] - m["missing_values"], color=C["mint"]),
                    dict(name="Missing", value=max(m["missing_values"], 0.0001), color=C["rose"])],
                   f"{m['completeness']}%", "lengkap", 240), "pf_comp")
with c3:
    with card("Missing Values per Fitur", "Jumlah missing value tiap kolom"):
        show(bars([dict(feature=x["feature"], missing=x["missing"]) for x in p], "feature",
                  [dict(key="missing", name="Missing", color=C["rose"])], horizontal=True, height=240, y_domain=(0, 5)), "pf_miss")
        if m["missing_values"] == 0:
            st.caption("Semua kolom 0 missing value.")

with card("Unique Value Distribution", "Jumlah nilai unik per fitur — fitur biner (2) mudah di-encode; fitur kontinu memiliki banyak nilai unik."):
    srt = sorted(p, key=lambda x: -x["unique"])
    show(bars([dict(feature=x["feature"], unique=x["unique"]) for x in srt], "feature",
              [dict(key="unique", name="Unique values", color=C["primary"])], x_angle=True, height=340, labels=True), "pf_uniq")

with card():
    section_title("Tabel Profiling", "Cari, urutkan, dan ekspor profil tiap kolom")
    import pandas as pd
    df = pd.DataFrame([{"Feature Name": x["feature"] + (" [Target]" if x["role"] == "Target" else ""), "Data Type": x["dtype"],
                        "Attribute Type": x["attribute_type"], "Unique Values": x["unique"], "Missing Values": x["missing"],
                        "Missing %": x["missing_pct"], "Data Status": x["status"]} for x in p])
    data_grid(df, "pf_tbl", "dry_eye_profiling", page_sizes=(10, 26), display={"Missing %": pct_raw})
