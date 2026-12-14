import pandas as pd
import streamlit as st

from components.charts import bars, donut, show
from components.tables import data_grid, preview_table
from components.theme import C, badge, callout, card, esc, flow_strip, html, kv_list, page_header, section_title, seg, stat_row
from utils.data_loader import load_analytics
from utils.formatting import n

d = load_analytics()
s = d["smote"]
page_header("SMOTE & Data Balancing", "Synthetic Minority Over-sampling Technique untuk menyeimbangkan kelas target",
            [badge(f"SMOTE benar-benar dijalankan (imbalanced-learn {d['model']['imblearn_version']})", "mint", True)])

flow_strip([
    dict(label="Original Dataset", sub=f"{n(s['samples_before'])} sampel", icon="database", tone="sky"),
    dict(label="Class Distribution", sub=f"Y {n(s['before']['+1'])} : N {n(s['before']['-1'])}", icon="pie", tone="amber"),
    dict(label="SMOTE", sub=f"k = {s['params']['k_neighbors']}", icon="sparkles", tone="violet"),
    dict(label="Balanced Dataset", sub=f"{n(s['samples_after'])} sampel", icon="scale", tone="mint"),
])

stat_row([("Sampel sebelum", n(s["samples_before"])), ("Sampel sesudah", n(s["samples_after"]), None, C["mint"]),
          ("Sampel sintetis ditambahkan", f"+{n(s['synthetic'])}", f"kelas {s['synthetic_class']}", C["violet"])])


def dist(c):
    return [dict(name="Y · +1", value=c["+1"], color=C["pos"]), dict(name="N · −1", value=c["-1"], color=C["neg"])]


view = seg("Tampilan", {"donut": "Donut", "bar": "Bar"}, "sm_view")
c1, c2 = st.columns(2)
for col, ttl, sub, cnt, tot, k in ((c1, "Sebelum SMOTE", s["imbalance_ratio_before"], s["before"], s["samples_before"], "b"),
                                   (c2, "Sesudah SMOTE", s["imbalance_ratio_after"], s["after"], s["samples_after"], "a")):
    with col, card(ttl, f"Rasio Y:N = {sub}"):
        if view == "donut":
            show(donut(dist(cnt), n(tot), "sampel", 270), f"sm_donut_{k}")
        else:
            show(bars([dict(name=x["name"], jumlah=x["value"]) for x in dist(cnt)], "name", [dict(key="jumlah", name="Sampel", color=C["pos"])],
                      color_by_point=[C["pos"], C["neg"]], labels=True, height=270, y_domain=(0, s["after"]["+1"])), f"sm_bar_{k}")

c1, c2 = st.columns(2)
for col, (k, nm) in zip((c1, c2), (("+1", "Kelas Y (+1)"), ("-1", "Kelas N (−1)"))):
    with col, card():
        diff = s["after"][k] - s["before"][k]
        st.caption(nm)
        html(f'<div style="font-size:1.6rem;font-weight:800">{n(s["before"][k])} → <span style="color:{C["pos"] if k == "+1" else C["neg"]}">{n(s["after"][k])}</span> '
             + (badge(f"▲ +{n(diff)}", "mint") if diff > 0 else "") + "</div>")

rows = [dict(Class="Y · Dry Eye (+1)", before=s["before"]["+1"], after=s["after"]["+1"]),
        dict(Class="N · No Dry Eye (−1)", before=s["before"]["-1"], after=s["after"]["-1"]),
        dict(Class="Total", before=s["samples_before"], after=s["samples_after"])]
df = pd.DataFrame([{"Class": r["Class"], "Before SMOTE": r["before"], "% Before": round(100 * r["before"] / s["samples_before"], 2),
                    "After SMOTE": r["after"], "% After": round(100 * r["after"] / s["samples_after"], 2), "Change": r["after"] - r["before"]} for r in rows])
with card():
    section_title("Perbandingan Kelas")
    data_grid(df, "sm_cmp", "smote_comparison", page_sizes=(10,),
              display={"Before SMOTE": n, "% Before": lambda v: f"{v}%", "After SMOTE": n, "% After": lambda v: f"{v}%",
                       "Change": lambda v: f"+{n(v)}" if v > 0 else n(v)})

c1, c2 = st.columns(2)
with c1, card():
    section_title("Parameter SMOTE")
    pr = s["params"]
    kv_list([("Sampling strategy", pr["sampling_strategy"]), ("k_neighbors", pr["k_neighbors"]), ("random_state", pr["random_state"]),
             ("Library", f"{pr['library']} {d['model']['imblearn_version']}")])
with c2, card():
    section_title("Contoh sampel sintetis", "5 fitur pertama (skala Min-Max) dari 8 sampel sintetis pertama")
    preview_table(s["synthetic_preview"], s["preview_cols"])

with card():
    section_title("SMOTE di dalam setiap fold", "Saat evaluasi, SMOTE hanya diterapkan pada data training agar data testing tetap murni (tanpa data leakage).")
    fdf = pd.DataFrame([{"Fold": f"Fold {f['fold']}", "Training (asli)": f["train_count"], "Y (+1)": f["train_pos"], "N (−1)": f["train_neg"],
                         "Training setelah SMOTE": f["train_after_smote"], "Testing (tidak di-SMOTE)": f["test_count"]} for f in d["cv"]["folds"]])
    data_grid(fdf, "sm_fold", "smote_per_fold", page_sizes=(5,), default_page_size=5, display={c: n for c in fdf.columns if c != "Fold"})
callout("primary", "Catatan metodologi", esc(s["note"]))
