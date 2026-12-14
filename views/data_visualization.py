import pandas as pd
import streamlit as st

from components.charts import bars, boxplot, donut, heatmap, histogram, show
from components.helpers import stretch_call
from components.tables import data_grid
from components.theme import C, PALETTE, badge, callout, card, esc, html, page_header, section_title, seg, stat_row
from utils.data_loader import load_analytics
from utils.formatting import fmt, n, p_fmt, pct_raw

d = load_analytics()
m = d["meta"]
page_header("Data Visualization", "Eksplorasi distribusi, hubungan antar fitur, dan analisis statistik terhadap target Dry Eye Disease.")

tabs = st.tabs(["Numerical", "Categorical", "Target", "Target-Based", "Correlation", "Significance",
                "Cramér's V", "Aggregation"])


def numeric_dist():
    names = list(d["numeric_stats"])
    c1, c2, c3 = st.columns([1.4, 1.6, 1])
    with c1:
        view = seg("Tampilan", {"single": "Satu fitur", "grid": "Grid semua fitur"}, "nd_view")
    with c2:
        f = st.selectbox("Fitur", names, key="nd_feat", disabled=(view != "single"))
    with c3:
        kde = st.toggle("Kurva KDE", value=True, key="nd_kde")
    if view == "single":
        s = d["numeric_stats"][f]
        with card(f"Distribusi {f}", f"Histogram 20 bin{' + KDE (Gaussian)' if kde else ''} · n = {n(s['count'])}"):
            show(histogram(s["hist"], s["kde"], kde, height=330), "nd_single")
        stat_row([(k, fmt(v, 2)) for k, v in [("Mean", s["mean"]), ("Median", s["median"]), ("Std Dev", s["std"]), ("Minimum", s["min"]),
                                              ("Maximum", s["max"]), ("Q1", s["q1"]), ("Q3", s["q3"])]], 7)
        st.caption(f"Skewness {fmt(s['skew'], 3)} · Kurtosis {fmt(s['kurtosis'], 3)}. Standard deviasi dihitung sebagai sampel (ddof = 1).")
    else:
        for i in range(0, len(names), 3):
            for j, (col, nm) in enumerate(zip(st.columns(3), names[i:i + 3])):
                with col:
                    s = d["numeric_stats"][nm]
                    with card(nm, f"mean {fmt(s['mean'], 1)} · std {fmt(s['std'], 1)}"):
                        show(histogram(s["hist"], s["kde"], kde, height=170, color=PALETTE[(i + j) % len(PALETTE)]), f"nd_grid_{nm}")


def categorical_dist():
    names = [k for k in d["categorical_stats"] if k != "Target"]
    f = st.selectbox("Fitur", names, key="cd_feat")
    vals = d["categorical_stats"][f]["values"]
    colors = [C["primary"], C["sky"], C["mint"], C["amber"]]
    c1, c2 = st.columns(2)
    with c1:
        with card(f"Frekuensi {f}", "Bar chart"):
            show(bars(vals, "value", [dict(key="count", name="Frekuensi", color=C["primary"])],
                      color_by_point=[colors[i % 4] for i in range(len(vals))], labels=True, height=280), "cd_bar")
    with c2:
        with card("Persentase", "Donut chart"):
            show(donut([dict(name=v["value"], value=v["count"], color=colors[i % 4]) for i, v in enumerate(vals)],
                       n(sum(v["count"] for v in vals)), "sampel", 280), "cd_donut")
    with card():
        section_title("Frequency Table", "Seluruh fitur kategorikal · frekuensi dan persentase")
        rows = [dict(Feature=k, Value=x["value"], Frequency=x["count"], Percentage=x["pct"])
                for k, v in d["categorical_stats"].items() if k != "Target" for x in v["values"]]
        data_grid(pd.DataFrame(rows), "cd_tbl", "categorical_frequency", page_sizes=(10, 28),
                  display={"Frequency": n, "Percentage": pct_raw})


def target_dist():
    t = [dict(name="Y · Dry Eye (+1)", value=m["target_y"], color=C["pos"]), dict(name="N · No Dry Eye (−1)", value=m["target_n"], color=C["neg"])]
    c1, c2 = st.columns(2)
    with c1:
        with card("Distribusi Target (Donut)", "Dry Eye Disease"):
            show(donut(t, n(m["total_rows"]), "total sampel", 300), "td_donut")
    with c2:
        with card("Perbandingan Kelas (Bar)", "Jumlah sampel tiap kelas"):
            show(bars([dict(name=x["name"], jumlah=x["value"]) for x in t], "name", [dict(key="jumlah", name="Sampel", color=C["primary"])],
                      color_by_point=[C["pos"], C["neg"]], labels=True, height=300), "td_bar")
    stat_row([("Sampel Y", n(m["target_y"]), f"{m['target_y'] / m['total_rows'] * 100:.2f}%", C["pos"]),
              ("Sampel N", n(m["target_n"]), f"{m['target_n'] / m['total_rows'] * 100:.2f}%", C["neg"]),
              ("Selisih kelas", n(m["target_y"] - m["target_n"]), "Y − N"),
              ("Rasio Y : N", f"{m['target_y'] / m['target_n']:.2f} : 1")])
    callout("amber", "Dataset tidak seimbang",
            f"Kelas Y mendominasi. Model yang selalu menebak Y akan mencapai akurasi {m['target_y'] / m['total_rows'] * 100:.2f}% — sebab itu SMOTE "
            "dipakai saat training dan metrik precision/recall/specificity ditampilkan, bukan hanya akurasi.")


def target_analysis():
    numeric = [k for k in d["numeric_stats"] if k not in ("Sleep quality", "Stress level")]
    ordinal = list(d["ordinal_stats"])
    cats = [k for k in d["categorical_stats"] if k != "Target"]
    opts = cats + ordinal + numeric
    c1, c2, c3 = st.columns([1.5, 1, 1])
    f = c1.selectbox("Fitur", opts, key="ta_feat")
    is_num = f in numeric
    with c2:
        mode = seg("Mode", {"grouped": "Grouped", "stacked": "Stacked"}, "ta_mode") if not is_num else "grouped"
    with c3:
        pv = seg("Nilai", {"count": "Jumlah", "pct": "Persentase"}, "ta_pv") if not is_num else "count"
    if is_num:
        with card(f"{f} berdasarkan target", "Histogram bertumpuk: Y (Dry Eye) dan N (No Dry Eye)"):
            show(histogram(d["numeric_stats"][f]["hist"], split_target=True, height=330), "ta_hist")
        return
    src = d["ordinal_stats"][f] if f in ordinal else d["categorical_stats"][f]["values"]
    rows = [{"value": v["value"], "Y": v["y"], "N": v["n"], "total": v["count"],
             "Y%": round(100 * v["y"] / v["count"], 2), "N%": round(100 * v["n"] / v["count"], 2)} for v in src]
    series = ([dict(key="Y", name="Y (Dry Eye)", color=C["pos"]), dict(key="N", name="N (No Dry Eye)", color=C["neg"])] if pv == "count"
              else [dict(key="Y%", name="Y %", color=C["pos"]), dict(key="N%", name="N %", color=C["neg"])])
    with card(f"{f} × Dry Eye Disease", f"{'Grouped' if mode == 'grouped' else 'Stacked'} bar · {'jumlah sampel' if pv == 'count' else 'persentase baris'}"):
        show(bars(rows, "value", series, height=300, stacked=(mode == "stacked"), labels=(mode == "grouped"),
                  tick_suffix="%" if pv == "pct" else ""), "ta_bar")
    c1, c2 = st.columns(2)
    with c1:
        with card("Crosstab (jumlah)"):
            df = pd.DataFrame([{f: r["value"], "Y": r["Y"], "N": r["N"], "Total": r["total"]} for r in rows])
            stretch_call(st.dataframe, df, hide_index=True)
    with c2:
        with card("Crosstab (persentase per baris)"):
            df = pd.DataFrame([{f: r["value"], "Y %": pct_raw(r["Y%"]), "N %": pct_raw(r["N%"])} for r in rows])
            stretch_call(st.dataframe, df, hide_index=True)


def correlation():
    c = d["correlation"]
    method = seg("Metode", {"pearson": "Pearson", "spearman": "Spearman"}, "co_m")
    with card("Correlation Heatmap", f"{len(c['features'])} fitur (numerik + biner ter-encode + target Y=1/N=0)"):
        show(heatmap(c["features"], c["pearson"] if method == "pearson" else c["spearman"]), "co_heat")
    key = "pearson_r" if method == "pearson" else "spearman_rho"
    srt = sorted(c["significance"], key=lambda s: -abs(s[key]))
    top = [s for s in srt if s["f1"] == "Dry Eye Disease" or s["f2"] == "Dry Eye Disease"][:5]
    c1, c2 = st.columns(2)
    with c1:
        with card(f"Korelasi terkuat dengan target ({method})", "5 fitur dengan |korelasi| tertinggi terhadap Dry Eye Disease"):
            rows = []
            for s in top:
                o = s["f2"] if s["f1"] == "Dry Eye Disease" else s["f1"]
                v = s[key]
                left = "50%" if v >= 0 else f"{50 + v * 500}%"
                rows.append(f'<div style="display:flex;align-items:center;gap:.8rem;font-size:.85rem;margin-bottom:.5rem">'
                            f'<b style="width:11rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{esc(o)}</b>'
                            f'<div style="position:relative;height:12px;flex:1;border-radius:999px;background:rgb(var(--soft))">'
                            f'<div style="position:absolute;top:0;bottom:0;left:50%;width:1px;background:rgb(var(--line))"></div>'
                            f'<div style="position:absolute;top:0;bottom:0;border-radius:999px;background:{C["primary"] if v >= 0 else C["rose"]};left:{left};width:{abs(v) * 500}%"></div></div>'
                            f'<b style="width:4.5rem;text-align:right">{v:.4f}</b></div>')
            html("".join(rows))
    with c2:
        callout("primary", "Cara membaca",
                "Nilai mendekati +1 (biru) = hubungan positif kuat, mendekati −1 (merah muda) = hubungan negatif kuat, mendekati 0 = hampir tidak ada "
                "hubungan linear/monotonik. Pada dataset ini sebagian besar korelasi sangat kecil (|r| &lt; 0.05).<br>"
                + badge("Pearson: linear", "primary") + badge("Spearman: rank", "violet"))


def significance():
    c = d["correlation"]
    only = st.toggle("Hanya yang signifikan", key="sg_only")
    rows = [dict(s, sig=(s["pearson_p"] < c["alpha"] and s["spearman_p"] < c["alpha"])) for s in c["significance"]]
    n_sig = sum(r["sig"] for r in rows)
    stat_row([("Pasangan fitur", str(len(rows))), ("Significant", str(n_sig), None, C["mint"]),
              ("Not Significant", str(len(rows) - n_sig)), ("Batas signifikansi", f"p < {c['alpha']}")])
    data = [r for r in rows if r["sig"]] if only else rows
    df = pd.DataFrame([{"Feature 1": r["f1"], "Feature 2": r["f2"], "Pearson r": r["pearson_r"], "Pearson p-value": r["pearson_p"],
                        "Spearman rho": r["spearman_rho"], "Spearman p-value": r["spearman_p"],
                        "Significance Status": "Significant" if r["sig"] else "Not Significant"} for r in data])
    with card():
        section_title("Uji Signifikansi Korelasi", "Status 'Significant' bila Pearson p-value DAN Spearman p-value keduanya < 0.05. Urutkan melalui menu urutan.")
        data_grid(df, "sg_tbl", "correlation_significance", page_sizes=(10, 15, 50, 100), default_page_size=15, column_filters=True,
                  initial_sort=("Pearson p-value", False),
                  display={"Pearson r": lambda v: f"{v:.4f}", "Pearson p-value": p_fmt, "Spearman rho": lambda v: f"{v:.4f}", "Spearman p-value": p_fmt})


def association():
    ch = d["chi_square"]
    with card("Asosiasi Fitur Kategorikal dengan Dry Eye Disease", "Cramér's V (0 = tidak ada asosiasi, 1 = asosiasi sempurna)"):
        top = [dict(feature=r["f1"], v=r["cramers_v"]) for r in ch["target_ranking"]]
        show(bars(top, "feature", [dict(key="v", name="Cramér's V", color=C["violet"])], horizontal=True, height=440, tick_fmt=".3f"), "as_bar")
    with card():
        section_title("Chi-Square & Cramér's V — seluruh pasangan", f"{len(ch['rows'])} pasangan fitur kategorikal · signifikan bila p < {ch['alpha']}")
        df = pd.DataFrame([{"Feature 1": r["f1"], "Feature 2": r["f2"], "Chi-Square Statistic": r["chi2"], "p-value": r["p"],
                            "Cramér's V": r["cramers_v"], "Status": "Significant" if r["significant"] else "Not Significant"} for r in ch["rows"]])
        data_grid(df, "as_tbl", "chi_square_cramers_v", page_sizes=(10, 15, 50, 105), default_page_size=15, initial_sort=("p-value", False),
                  display={"Chi-Square Statistic": lambda v: f"{v:.4f}", "p-value": p_fmt, "Cramér's V": lambda v: f"{v:.4f}"})
    callout("primary", "Metode", "Chi-square dihitung dari tabel kontingensi tanpa koreksi kontinuitas (scipy.stats.chi2_contingency, correction=False). "
            "Cramér's V = √(χ² / (n · min(r−1, c−1))).")


def aggregation():
    a = d["aggregation"]
    metric = st.selectbox("Metrik agregasi", ["sum", "average", "max", "min"], index=1, format_func=str.upper, key="ag_metric")
    with card("Perbandingan Agregasi", "Pilih metrik agregasi untuk dibandingkan antar fitur numerik"):
        show(bars(a, "feature", [dict(key=metric, name=metric.upper(), color=C["sky"])], x_angle=True, height=320), "ag_bar")
    with card():
        section_title("Numerical Aggregation", "SUM · COUNT · AVERAGE · MAX · MIN dari data asli (Blood pressure sudah dipisah menjadi Systolic & Diastolic)")
        df = pd.DataFrame([{"Feature": r["feature"], "SUM": r["sum"], "COUNT": r["count"], "AVERAGE": r["average"], "MAX": r["max"], "MIN": r["min"]} for r in a])
        data_grid(df, "ag_tbl", "numerical_aggregation", page_sizes=(12,), default_page_size=12,
                  display={"SUM": lambda v: fmt(v, 2), "COUNT": n, "AVERAGE": lambda v: fmt(v, 4), "MAX": lambda v: fmt(v, 2), "MIN": lambda v: fmt(v, 2)})


for tab, fn in zip(tabs, [numeric_dist, categorical_dist, target_dist, target_analysis, correlation, significance, association, aggregation]):
    with tab:
        fn()
