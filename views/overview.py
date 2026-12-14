import streamlit as st

from components.charts import bars, donut, lines, show
from components.theme import C, badge, callout, card, esc, html, kpi_row, page_header, seg, stat_row
from utils.data_loader import load_analytics
from utils.feature_summary import summarize
from utils.formatting import fmt, n, pct

d = load_analytics()
m, cv = d["meta"], d["cv"]["summary"]
page_header("Dry Eye Disease Analysis Dashboard", "Interactive data analysis and machine learning evaluation",
            [badge(f"Data hasil perhitungan Python · {m['source_file']}", "primary", True)])

fs = summarize(d)
kpi_row([
    dict(label="Total Dataset", value=n(m["total_rows"]), hint="baris data", tone="primary", icon="database"),
    dict(label="Total Features", value=n(fs["features"]), hint=f"+ 1 target · {fs['after']} fitur setelah Blood pressure dipisah", tone="sky", icon="puzzle"),
    dict(label="Numerical Features", value=n(fs["numeric"]), hint="termasuk Blood pressure (sistolik/diastolik)", tone="mint", icon="hash"),
    dict(label="Categorical Features", value=n(fs["categorical"]), hint="Gender + 13 fitur biner Y/N", tone="violet", icon="type"),
    dict(label="Missing Values", value=n(m["missing_values"]), hint=f"{m['completeness']}% data lengkap", tone="amber", icon="ban"),
    dict(label="Duplicate Data", value=n(m["duplicates"]), hint="baris duplikat penuh", tone="rose", icon="copy"),
    dict(label="Training Data", value=n(m["train_per_fold"]), hint="per fold (80%) sebelum SMOTE", tone="sky", icon="layers"),
    dict(label="Testing Data", value=n(m["test_per_fold"]), hint="per fold (20%)", tone="primary", icon="flask"),
])

st.page_link("views/cross_validation.py", label="Lihat hasil model", icon=":material/arrow_forward:")

tgt = [dict(name="Y · Dry Eye", value=m["target_y"], color=C["pos"]), dict(name="N · No Dry Eye", value=m["target_n"], color=C["neg"])]
cat_bars = []
for k, v in d["categorical_stats"].items():
    if k == "Target":
        continue
    yes = next((x for x in v["values"] if x["value"] in ("Y", "M")), None)
    cat_bars.append(dict(feature=k, pct=yes["pct"] if yes else 0))
cat_bars.sort(key=lambda r: -r["pct"])

c1, c2 = st.columns([1, 2])
with c1:
    with card("Distribusi Dry Eye Disease", "Perbandingan kelas Y dan N"):
        view = seg("Tampilan", {"donut": "Donut", "bar": "Bar"}, "ov_tgt")
        if view == "donut":
            show(donut(tgt, pct(m["target_y"] / m["total_rows"], 1), "kelas Y"), "ov_tgt_donut")
        else:
            show(bars([dict(name=t["name"], jumlah=t["value"]) for t in tgt], "name",
                      [dict(key="jumlah", name="Jumlah", color=C["primary"])], color_by_point=[C["pos"], C["neg"]],
                      labels=True, height=260), "ov_tgt_bar")
        st.caption(f"Rasio kelas Y : N = {m['target_y'] / m['target_n']:.2f} : 1 — dataset tidak seimbang.")
with c2:
    with card("Fitur Kategorikal", "Persentase nilai 'Yes' (Gender: Male)"):
        show(bars(cat_bars, "feature", [dict(key="pct", name="% Yes", color=C["violet"])], horizontal=True, height=330,
                  y_domain=(0, 100), tick_suffix="%", labels=True, label_fmt=lambda v: f"{v:.0f}%", tick_fmt=".0f"), "ov_cat")

c1, c2 = st.columns([2, 1])
with c1:
    with card("Ringkasan Fitur Numerik", "Mean (titik), rentang Q1–Q3 (pita), min–max"):
        rows = []
        for k, s in d["numeric_stats"].items():
            sc = lambda v: (v - s["min"]) / (s["max"] - s["min"]) * 100
            rows.append(f'<div class="dy-row" title="{esc(k)}: mean {s["mean"]}, median {s["median"]}, std {s["std"]}">'
                        f'<b>{esc(k)}</b><div class="tr"><div class="bd" style="left:{sc(s["q1"]):.2f}%;width:{sc(s["q3"]) - sc(s["q1"]):.2f}%"></div>'
                        f'<div class="dt" style="left:{sc(s["mean"]):.2f}%"></div></div>'
                        f'<span class="vv"><b>{fmt(s["mean"], 1)}</b> ({fmt(s["min"], 0)}–{fmt(s["max"], 0)})</span></div>')
        html("".join(rows))
with c2:
    with card("Data Completeness", "Kelengkapan data seluruh kolom"):
        show(donut([dict(name="Terisi", value=m["total_rows"] * m["raw_columns"] - m["missing_values"], color=C["mint"]),
                    dict(name="Missing", value=max(m["missing_values"], 0.0001), color=C["rose"])],
                   f"{m['completeness']}%", "lengkap", 250), "ov_complete")
        full = sum(1 for p in d["profiling"] if 100 - p["missing_pct"] == 100)
        stat_row([("Kolom lengkap", f"{full}/{len(d['profiling'])}"), ("Missing", n(m["missing_values"]))])

folds = [dict(fold=f"Fold {f['fold']}", test=round(f["test_accuracy"] * 100, 2), train=round(f["train_accuracy"] * 100, 2)) for f in d["cv"]["folds"]]
c1, c2 = st.columns([2, 1])
with c1:
    with card("Ringkasan Hasil Model", f"AdaBoost + Decision Stump · {d['model']['n_estimators']} estimator · Stratified 5-Fold"):
        show(lines(folds, "fold", [dict(key="test", name="Testing acc (%)", color=C["primary"]),
                                   dict(key="train", name="Training acc (%)", color=C["sky"])], area=True, height=250,
                   y_domain=(40, 80), tick_suffix="%"), "ov_folds")
        st.page_link("views/evaluation.py", label="Detail evaluasi", icon=":material/arrow_forward:")
with c2:
    with card("Performa Rata-rata"):
        ev = d["evaluation"]["metrics"]
        stat_row([("Rata-rata akurasi 5-Fold", pct(cv["mean_accuracy"]), f"± {pct(cv['std_accuracy'])} antar fold", C["primary"])])
        stat_row([("Precision", pct(ev["precision"]), None, C["violet"]), ("Recall", pct(ev["recall"]), None, C["mint"])])
        stat_row([("F1 Score", pct(ev["f1"]), None, C["amber"]), ("Specificity", pct(ev["specificity"]), None, C["teal"])])
        callout("amber", "Catatan interpretasi",
                f"Akurasi {pct(cv['mean_accuracy'], 1)} berada di bawah baseline kelas mayoritas ({pct(cv['baseline_majority'], 1)}). "
                "Pada data ini fitur belum cukup informatif untuk memisahkan kelas — ini hasil asli model, bukan simulasi.")
