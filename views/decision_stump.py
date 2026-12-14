import pandas as pd
import streamlit as st

from components.charts import bars, show
from components.model_viz import decision_tree
from components.tables import data_grid
from components.theme import C, badge, callout, card, esc, html, page_header, section_icon, section_title, stat_row
from utils.data_loader import load_analytics

d = load_analytics()
stumps, m = d["stumps"], d["model"]
N = len(stumps)
page_header("Decision Stump Visualization", "Pohon keputusan satu-level (weak learner) yang diambil langsung dari model AdaBoost final",
            [badge("Tree dari model aktual · bukan ilustrasi", "rose", True)])

ss = st.session_state
ss.setdefault("stump_round", 1)
if "stump_pending" in ss:  # pilihan dari tabel (diterapkan sebelum widget dibuat)
    r = ss.pop("stump_pending")
    ss.stump_round = ss.stump_sel = ss.stump_sld = r
ss.setdefault("stump_sel", ss.stump_round)
ss.setdefault("stump_sld", ss.stump_round)


def _from_sel():
    ss.stump_round = ss.stump_sld = ss.stump_sel


def _from_sld():
    ss.stump_round = ss.stump_sel = ss.stump_sld


c1, c2 = st.columns([2, 1])
c1.selectbox("Estimator ke-", list(range(1, N + 1)), key="stump_sel", on_change=_from_sel,
             format_func=lambda r: f"Round {r} — {stumps[r - 1]['feature']}")
c2.slider("Pilih ronde", 1, N, key="stump_sld", on_change=_from_sld)
rd = ss.stump_round
s = stumps[rd - 1]

c1, c2 = st.columns([2, 1])
with c1, card(f"Decision Stump · Round {s['round']} dari {N}", f"Split pada \"{s['feature']}\""):
    decision_tree(s)
with c2, card():
    section_icon("info", "Panel Informasi")
    stat_row([("Weak learner", "DecisionTreeClassifier")])
    stat_row([("Maximum depth", m["max_depth"])])
    stat_row([("Feature yang digunakan", s["feature"], "fitur biner (threshold 0.5)" if s["is_binary"] else f"threshold {s['threshold_original']:.2f} (satuan asli)")])
    stat_row([("Weighted error ε", f"{s['error']:.4f}", None, C["rose"]), ("Model weight α", f"{s['alpha']:.4f}", None, C["primary"])])
    lf = "+1 (Dry Eye)" if s["left"]["predicted"] == 1 else "−1 (No Dry Eye)"
    rt = "+1 (Dry Eye)" if s["right"]["predicted"] == 1 else "−1 (No Dry Eye)"
    html(f'<div class="dy-stat"><div class="lb">Prediksi tiap leaf</div><div>≤ threshold → <b>{lf}</b></div><div>&gt; threshold → <b>{rt}</b></div></div>')

callout("primary", "Konfigurasi model",
        f"Pohon di atas berasal dari model final yang dilatih pada seluruh dataset ({d['meta']['total_rows']:,} baris) yang sudah di-SMOTE ({d['smote']['samples_after']:,} sampel), "
        f"{m['n_estimators']} estimator, random_state {m['random_state']}. Model 5-Fold CV memiliki stump-nya sendiri per fold. Fitur numerik dilatih pada skala log1p + Min-Max; "
        "threshold ditampilkan kembali dalam satuan asli (expm1 dari inversi Min-Max). \"samples\" dan \"gini\" berasal dari weighted tree pada ronde tersebut "
        "(value = proporsi berbobot [−1, +1]).")

usage: dict[str, int] = {}
for x in stumps:
    usage[x["feature"]] = usage.get(x["feature"], 0) + 1
usage_l = sorted(({"feature": k, "n": v} for k, v in usage.items()), key=lambda r: -r["n"])
c1, c2 = st.columns([1, 2])
with c1, card("Fitur yang dipilih stump", f"Frekuensi dari {N} stump"):
    show(bars(usage_l, "feature", [dict(key="n", name="Jumlah stump", color=C["rose"])], horizontal=True, labels=True,
              height=max(260, len(usage_l) * 28)), "ds_usage")
with c2, card():
    section_title(f"Seluruh {N} stump", "Pilih baris (kotak centang) untuk menampilkan pohonnya")
    df = pd.DataFrame([{"Round": x["round"], "Split Feature": x["feature"], "Threshold": 0.5 if x["is_binary"] else x["threshold_original"],
                        "≤ leaf": x["left"]["predicted"], "> leaf": x["right"]["predicted"], "ε": x["error"], "α": x["alpha"]} for x in stumps])
    leaf = lambda v: "+1" if v == 1 else "−1"
    sel = data_grid(df, "ds_tbl", "decision_stumps", selectable=True, page_sizes=(10, 25, 50),
                    display={"Threshold": lambda v: f"{float(v):.2f}", "≤ leaf": leaf, "> leaf": leaf, "ε": lambda v: f"{v:.4f}", "α": lambda v: f"{v:.4f}"})
    if len(sel):
        pick = int(sel.iloc[0]["Round"])
        if pick != ss.get("stump_lastpick"):
            ss.stump_lastpick = pick
            if pick != ss.stump_round:
                ss.stump_pending = pick
                st.rerun()
