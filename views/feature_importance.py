import pandas as pd
import streamlit as st

from components.charts import bars, show
from components.tables import data_grid
from components.theme import C, callout, card, chip, esc, html, page_header, section_title, seg, stat_row

from utils.data_loader import load_analytics

d = load_analytics()
fi = d["feature_importance"]
allr = fi["ranking"]
page_header("Feature Importance", "Kontribusi tiap fitur pada model AdaBoost (feature_importances_ dari scikit-learn)")

top1 = allr[0]
with card():
    c1, c2 = st.columns([3, 2])
    with c1:
        html(f'<div style="display:flex;gap:1.1rem;align-items:center">{chip("crown", "primary", 30, 64)}<div>'
             f'<div class="dy-kv" style="background:none;padding:0"><span style="font-size:.7rem;font-weight:800;letter-spacing:.06em;text-transform:uppercase">Fitur paling berpengaruh</span></div>'
             f'<div style="font-size:1.9rem;font-weight:800">{esc(top1["feature"])}</div>'
             f'<div style="font-size:.85rem;color:rgb(var(--muted))">Importance {top1["importance"]:.4f} · dipilih pada {top1["stump_count"]} dari {d["model"]["n_estimators"]} stump</div></div></div>')
    with c2:
        stat_row([(f"#{x['rank']}", x["feature"], f"{x['importance']:.4f}") for x in allr[1:3]])

c1, c2 = st.columns(2)
with c1:
    typ = seg("Tipe", {"all": "Semua", "numerical": "Numerik", "categorical": "Kategorikal"}, "fi_type")
with c2:
    topn = seg("Jumlah", {"10": "Top 10", "26": "Semua"}, "fi_n")
filtered = allr if typ == "all" else [x for x in allr if x["type"].lower() == typ]
top = filtered[:int(topn)]
shade = lambda i: C["primary"] if i == 0 else C["violet"] if i < 3 else C["sky"] if i < 6 else "#B6C2E0"
with card(f"Top {topn} Features", "Horizontal bar chart — skor importance (jumlah seluruh fitur = 1)"):
    show(bars(top, "feature", [dict(key="importance", name="Importance", color=C["primary"])], horizontal=True, height=max(300, len(top) * 34),
              color_by_point=[shade(i) for i in range(len(top))], tick_fmt=".3f", labels=True, label_fmt=lambda v: f"{v:.3f}"), "fi_bar")

with card():
    section_title("Full Feature Ranking", "Rank · Feature · Importance Score — cari, urutkan, filter, dan ekspor")
    df = pd.DataFrame([{"Rank": x["rank"], "Feature": x["feature"], "Type": x["type"], "Importance Score": x["importance"],
                        "Mean CV-fold importance": x["cv_mean_importance"], "Stump count": x["stump_count"]} for x in filtered])
    data_grid(df, "fi_tbl", "feature_importance", page_sizes=(13, 26), default_page_size=13, column_filters=True,
              display={"Importance Score": lambda v: f"{v:.4f}", "Mean CV-fold importance": lambda v: f"{v:.4f}"})
callout("amber", "Konfigurasi model untuk feature importance",
        f"{esc(fi['config'])} Konfigurasi ini berbeda dari model evaluasi 5-Fold (yang dilatih pada 80% data per fold); keduanya memakai parameter AdaBoost yang sama "
        f"(SAMME, depth 1, {d['model']['n_estimators']} estimator, random_state {d['model']['random_state']}).")
