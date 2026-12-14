import pandas as pd
import streamlit as st

from components.charts import bars, boxplot, histogram, show
from components.tables import data_grid, preview_table
from components.theme import C, badge, callout, card, esc, html, mapping, page_header, stat_row
from utils.bp import split_bp, verify
from utils.data_loader import load_analytics, load_model, load_processed, load_raw
from utils.formatting import fmt, n

d = load_analytics()
p = d["preprocessing"]
steps = p["steps"]
page_header("Data Preprocessing", "Pipeline preprocessing dari data mentah hingga siap model — buka tiap tahap untuk melihat detail dan perbandingan sebelum–sesudah.")

ss = st.session_state
ss.setdefault("pp_open", {"target": True})
ss.setdefault("pp_gen", 0)
all_open = all(ss.pp_open.get(s["key"]) for s in steps)
if st.button("Tutup semua" if all_open else "Buka semua", key="pp_toggle", icon=":material/unfold_more:"):
    ss.pp_open = {} if all_open else {s["key"]: True for s in steps}
    ss.pp_gen += 1
    st.rerun()

chips = '<span class="dy-chip sk">Raw Dataset</span>' + "".join(
    f'<span style="color:#8FD400">&rsaquo;</span><span class="dy-chip{" sk" if s["status"] == "skipped" else ""}">{i + 1}. {esc(s["title"])}</span>'
    for i, s in enumerate(steps))
html(f'<div class="dy-chips">{chips}</div>')

with card():
    st.markdown("**Raw Dataset**")
    st.caption("Dry_Eye_Dataset.xlsx — data asli tanpa perubahan")
    html(badge(f"{n(d['meta']['total_rows'])} baris", "sky") + badge(f"{d['meta']['raw_columns']} kolom", "violet"))


def before_after(before, after, cols):
    c1, c2 = st.columns(2)
    with c1:
        preview_table(before, cols, "Sebelum")
    with c2:
        preview_table(after, cols, "Sesudah")


def feat_select(key):
    feats = [f for f in p["features"] if f in d["numeric_stats"]]
    return st.selectbox("Fitur", feats, index=feats.index("Age"), key=f"pp_feat_{key}")


def detail(s):
    k = s["key"]
    if k == "target":
        mapping(s["mapping"])
        c1, c2 = st.columns(2)
        for col, ttl, sub, cnt in ((c1, "Sebelum", "Label asli", s["before_counts"]), (c2, "Sesudah", "Label polaritas", s["after_counts"])):
            with col, card(ttl, sub):
                show(bars([dict(k=a, v=b) for a, b in cnt.items()], "k", [dict(key="v", name="Jumlah", color=C["primary"])],
                          color_by_point=[C["pos"], C["neg"]], labels=True, height=180), f"pp_tgt_{ttl}")
        before_after(s["preview_before"], s["preview_after"], s["preview_cols"])
    elif k == "bp":
        raw_df = load_raw()
        if "Blood pressure" in raw_df.columns:
            sp = split_bp(raw_df["Blood pressure"])
            tbl = pd.concat([raw_df[["Blood pressure"]].rename(columns={"Blood pressure": "Blood pressure (1 fitur asli)"}),
                             sp.rename(columns={"Systolic": "Systolic (fitur 1)", "Diastolic": "Diastolic (fitur 2)"})], axis=1).head(20)
            with card("Blood pressure dibagi menjadi 2 fitur", "20 baris pertama: nilai Systolic = angka sebelum '/', Diastolic = angka sesudah '/'"):
                data_grid(tbl.reset_index(drop=True), "pp_bp_tbl", "blood_pressure_split", page_sizes=(10, 20), default_page_size=10)
            v = verify(raw_df, load_processed(), load_model())
            if v["ok"]:
                callout("mint", "Terverifikasi", f"Systolic & Diastolic pada tabel hasil preprocessing dihitung ulang langsung dari kolom Blood pressure asli "
                        f"(clip IQR → log1p → Min-Max dengan parameter model.json): {n(v['checked'])} nilai dicocokkan, 0 selisih.", icon_name="check")
            else:
                callout("amber", "Perlu dicek", f"{n(v['mismatch'])} dari {n(v['checked'])} nilai tidak cocok. {esc(v['note'])}", icon_name="alert")
        else:
            before_after(s["preview_before"], s["preview_after"], ["Blood pressure"])
            preview_table(s["preview_after"], s["preview_cols"], "Hasil pemisahan")
        st_ = s["stats"]
        stat_row([("Systolic min", st_["systolic_min"]), ("Systolic max", st_["systolic_max"]),
                  ("Diastolic min", st_["diastolic_min"]), ("Diastolic max", st_["diastolic_max"])])
    elif k == "binary":
        mapping(s["mapping"])
        html("".join(badge(f, "violet") for f in s["features"]))
        before_after(s["preview_before"], s["preview_after"], s["preview_cols"])
    elif k == "gender":
        mapping(s["mapping"])
        stat_row([(f"{a} (asli)", n(b)) for a, b in s["before_counts"].items()] + [(f"{a} (encoded)", n(b)) for a, b in s["after_counts"].items()])
        before_after(s["preview_before"], s["preview_after"], s["preview_cols"])
    elif k == "missing":
        stat_row([("Missing sebelum", s["missing_before"], None, C["rose"]), ("Missing sesudah", s["missing_after"], None, C["mint"]),
                  ("Fitur dengan missing", len(s["features_with_missing"])), ("Strategi", s["strategy"])])
        callout("primary" if s["applied"] else "mint", "Imputasi dijalankan" if s["applied"] else "Tidak ada imputasi yang dijalankan", esc(s["description"]))
        with card("Missing value per fitur (sebelum vs sesudah)"):
            show(bars(s["per_feature"], "feature", [dict(key="before", name="Sebelum", color=C["rose"]), dict(key="after", name="Sesudah", color=C["mint"])],
                      x_angle=True, height=280, y_domain=(0, 5)), "pp_missing")
    elif k == "outlier":
        feat = feat_select(k)
        o = next(x for x in p["outliers"] if x["feature"] == feat)
        lo, hi = min(o["box_before"]["min"], o["lower"]), max(o["box_before"]["max"], o["upper"])
        callout("amber" if s["total_outliers"] else "mint", f"{s['total_outliers']} outlier di-clip" if s["total_outliers"] else "Tidak ada outlier terdeteksi",
                f"Metode IQR pada {len(p['outliers'])} fitur numerik. " + ("Seluruh nilai berada di dalam batas Q1 − 1.5·IQR dan Q3 + 1.5·IQR, sehingga data sebelum dan sesudah identik." if s["total_outliers"] == 0 else ""))
        stat_row([("Q1", fmt(o["q1"], 2)), ("Q3", fmt(o["q3"], 2)), ("IQR", fmt(o["iqr"], 2)), ("Lower Bound", fmt(o["lower"], 2)),
                  ("Upper Bound", fmt(o["upper"], 2)), ("Outliers", fmt(o["outliers"], 2))], 6)
        with card(f"Boxplot {feat}", "Sebelum vs sesudah outlier handling"):
            show(boxplot([dict(label="Sebelum", box=o["box_before"], color=C["rose"]), dict(label="Sesudah", box=o["box_after"], color=C["mint"])], (lo, hi)), "pp_box")
            st.caption("Kotak = Q1–Q3, garis tebal = median, whisker = 1.5×IQR, lingkaran merah = outlier.")
        df = pd.DataFrame([{"Feature": x["feature"], "Q1": x["q1"], "Q3": x["q3"], "IQR": x["iqr"], "Lower Bound": x["lower"],
                            "Upper Bound": x["upper"], "Outliers": x["outliers"]} for x in p["outliers"]])
        data_grid(df, "pp_out_tbl", "outlier_iqr", page_sizes=(12,), default_page_size=12)
    elif k == "log":
        feat = feat_select(k)
        lg = next(x for x in p["log"] if x["feature"] == feat)
        c1, c2 = st.columns(2)
        with c1, card("Sebelum Log1p", f"skewness {fmt(lg['skew_before'], 4)} · mean {fmt(lg['mean_before'], 3)}"):
            show(histogram(lg["hist_before"], height=220, color=C["rose"]), "pp_log_b")
        with c2, card("Sesudah Log1p", f"skewness {fmt(lg['skew_after'], 4)} · mean {fmt(lg['mean_after'], 3)}"):
            show(histogram(lg["hist_after"], height=220, color=C["mint"]), "pp_log_a")
        before_after(s["preview_before"], s["preview_after"], s["preview_cols"])
        callout("primary", "Catatan", "Fitur pada dataset ini hampir simetris (skewness ≈ 0), sehingga log1p hanya menggeser skala dan bentuk distribusi "
                "berubah sedikit. Transformasi tetap dijalankan sesuai pipeline.")
    elif k == "scaling":
        feat = feat_select(k)
        sc = next(x for x in p["scaling"] if x["feature"] == feat)
        stat_row([("Min sebelum", fmt(sc["min_before"], 4)), ("Max sebelum", fmt(sc["max_before"], 4)), ("Range sebelum", fmt(sc["range_before"], 4)),
                  ("Min sesudah", str(sc["min_after"]), None, C["mint"]), ("Max sesudah", str(sc["max_after"]), None, C["mint"])])
        c1, c2 = st.columns(2)
        with c1, card("Sebelum scaling", "Skala log1p"):
            show(histogram(sc["hist_before"], height=220, color=C["rose"]), "pp_sc_b")
        with c2, card("Sesudah Min-Max", "Rentang [0, 1]"):
            show(histogram(sc["hist_after"], height=220, color=C["mint"]), "pp_sc_a")
        before_after(s["preview_before"], s["preview_after"], s["preview_cols"])
        df = pd.DataFrame([{"Feature": x["feature"], "Min (before)": x["min_before"], "Max (before)": x["max_before"],
                            "Range (before)": x["range_before"], "Min (after)": x["min_after"], "Max (after)": x["max_after"]} for x in p["scaling"]])
        data_grid(df, "pp_sc_tbl", "minmax_scaling", page_sizes=(12,), default_page_size=12)
    elif k == "prep":
        stat_row([("Matriks X", f"{n(s['rows'])} × {s['features']}"), ("Vektor y", f"{n(s['rows'])} × 1"), ("Fitur", s["features"])])
        preview_table(s["preview_after"], s["preview_cols"], "Preview data siap model")
    else:
        st.caption(f"Tahap ini tidak menjalankan transformasi. {s['description']}")


TXT = {"done": "Selesai", "applied": "Diterapkan", "skipped": "Tidak digunakan"}
for i, s in enumerate(steps):
    label = f"{i + 1}. {s['title']} — {TXT[s['status']]} · {n(s['rows'])} baris · {s['cols']} kolom" + "​" * st.session_state.pp_gen
    with st.expander(label, expanded=bool(ss.pp_open.get(s["key"]))):
        st.caption(s["description"])
        if s.get("change"):
            html(f'<div class="dy-kv"><span>Perubahan data:</span><b>{esc(s["change"])}</b></div>')
        detail(s)
