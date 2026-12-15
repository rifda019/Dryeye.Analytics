import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from components.charts import bars, donut, show
from components.tables import data_grid, preview_table
from components.theme import C, badge, callout, card, esc, flow_strip, html, kv_list, page_header, section_title, seg, stat_row
from utils.data_loader import load_analytics, load_model, load_raw
from utils.formatting import n, pct

d = load_analytics()
s = d["smote"]

# BEGIN-CV-HELPERS
NUM_COLS = ["Age", "Height", "Weight", "Sleep duration", "Sleep quality", "Stress level", "Systolic", "Diastolic", "Heart rate",
            "Daily steps", "Physical activity", "Average screen time"]
YN_COLS = ["Sleep disorder", "Wake up during night", "Feel sleepy during day", "Caffeine consumption", "Alcohol consumption", "Smoking",
           "Medical issue", "Ongoing medication", "Smart device before bed", "Blue-light filter", "Discomfort Eye-strain",
           "Redness in eye", "Itchiness/Irritation in eye"]


def _features(raw: pd.DataFrame):
    """Dataset mentah -> (X, y). Gender M=1, Y/N -> 1/0, tekanan darah dipecah, y: Y=+1 / N=-1."""
    df = raw.copy()
    bp = df["Blood pressure"].astype(str).str.split("/", expand=True)
    df["Systolic"], df["Diastolic"] = pd.to_numeric(bp[0], errors="coerce"), pd.to_numeric(bp[1], errors="coerce")
    X = pd.DataFrame(index=df.index)
    X["Gender"] = (df["Gender"].astype(str).str.upper() == "M").astype(float)
    for c in NUM_COLS:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    for c in YN_COLS:
        X[c] = (df[c].astype(str).str.upper() == "Y").astype(float)
    y = np.where(df["Dry Eye Disease"].astype(str).str.upper() == "Y", 1, -1)
    ok = X.notna().all(axis=1).to_numpy()
    return X[ok].reset_index(drop=True), y[ok]


def _make_prep(Xtr: pd.DataFrame):
    """Pipeline yang sama dengan aplikasi (IQR clip -> log1p -> Min-Max), parameter dipelajari HANYA dari data training."""
    q1, q3 = Xtr[NUM_COLS].quantile(0.25), Xtr[NUM_COLS].quantile(0.75)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

    def base(X):
        Z = X.copy()
        Z[NUM_COLS] = np.log1p(Z[NUM_COLS].clip(lower=lo, upper=hi, axis=1).clip(lower=0))
        return Z

    Ztr = base(Xtr)
    mn, mx = Ztr[NUM_COLS].min(), Ztr[NUM_COLS].max()
    rng = (mx - mn).replace(0, 1)

    def prep(X):
        Z = base(X)
        Z[NUM_COLS] = ((Z[NUM_COLS] - mn) / rng).clip(0, 1)
        return Z.to_numpy(dtype=float)

    return prep


def _ada(n_estimators: int, seed: int):
    kw = dict(estimator=DecisionTreeClassifier(max_depth=1, random_state=seed), n_estimators=n_estimators, random_state=seed)
    try:
        return AdaBoostClassifier(algorithm="SAMME", **kw)
    except TypeError:  # sklearn baru: parameter algorithm sudah dihapus (SAMME jadi default)
        return AdaBoostClassifier(**kw)


@st.cache_data(show_spinner="Menghitung akurasi 5-Fold sebelum & sesudah SMOTE…")
def cv_before_after(n_estimators: int, k: int, seed: int, n_splits: int) -> list[dict]:
    """5-Fold yang sama untuk dua skenario: tanpa SMOTE vs SMOTE hanya pada data training. Data testing tidak pernah di-SMOTE."""
    X, y = _features(load_raw())
    rows = []
    for i, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y), 1):
        prep = _make_prep(X.iloc[tr])
        Xtr, Xte, ytr, yte = prep(X.iloc[tr]), prep(X.iloc[te]), y[tr], y[te]
        before = accuracy_score(yte, _ada(n_estimators, seed).fit(Xtr, ytr).predict(Xte))
        Xs, ys = SMOTE(k_neighbors=k, random_state=seed).fit_resample(Xtr, ytr)
        after = accuracy_score(yte, _ada(n_estimators, seed).fit(Xs, ys).predict(Xte))
        rows.append(dict(fold=i, before=float(before), after=float(after), n_train=len(tr), n_train_smote=len(ys), n_test=len(te)))
    return rows
# END-CV-HELPERS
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

# ---------- Akurasi sebelum vs sesudah SMOTE ----------
with card():
    section_title("Akurasi Sebelum vs Sesudah SMOTE", "Rata-rata akurasi 5-Fold Cross Validation pada model AdaBoost + Decision Stump yang sama; data testing selalu murni (tidak di-SMOTE)")
    try:
        cvr = cv_before_after(len(load_model()["stumps"]), int(s["params"]["k_neighbors"]), int(s["params"]["random_state"]), len(d["cv"]["folds"]))
    except Exception as e:  # noqa: BLE001
        cvr = None
        st.error(f"Gagal menghitung akurasi: {e}", icon=":material/error:")
    if cvr:
        acc_b, acc_a = float(np.mean([r["before"] for r in cvr])), float(np.mean([r["after"] for r in cvr]))
        base = max(d["smote"]["before"].values()) / s["samples_before"]
        stat_row([("Akurasi sebelum SMOTE", pct(acc_b, 2), None, C["neg"]), ("Akurasi sesudah SMOTE", pct(acc_a, 2), None, C["mint"]),
                  ("Selisih", f"{(acc_a - acc_b) * 100:+.2f} poin", "sesudah − sebelum", C["violet"]), ("Baseline kelas mayoritas", pct(base, 2))])
        show(bars([dict(name="Sebelum SMOTE", akurasi=round(acc_b * 100, 2)), dict(name="Sesudah SMOTE", akurasi=round(acc_a * 100, 2)),
                   dict(name="Baseline mayoritas", akurasi=round(base * 100, 2))], "name", [dict(key="akurasi", name="Akurasi (%)", color=C["pos"])],
                  color_by_point=[C["neg"], C["mint"], C["amber"]], labels=True, height=270, y_domain=(0, 100), tick_suffix="%", legend=False), "sm_acc_cmp")
        adf = pd.DataFrame([{"Fold": f"Fold {r['fold']}", "Akurasi sebelum SMOTE": f"{r['before'] * 100:.2f}%", "Akurasi sesudah SMOTE": f"{r['after'] * 100:.2f}%",
                             "Selisih (poin)": f"{(r['after'] - r['before']) * 100:+.2f}", "Training": n(r["n_train"]),
                             "Training setelah SMOTE": n(r["n_train_smote"]), "Testing": n(r["n_test"])} for r in cvr])
        data_grid(adf, "sm_acc_fold", "smote_accuracy_per_fold", page_sizes=(5,), default_page_size=5)
        if acc_a < acc_b:
            st.info("Akurasi sesudah SMOTE lebih rendah karena data testing tetap tidak seimbang: SMOTE membuat model lebih peka pada kelas minoritas, "
                    "sehingga sebagian prediksi kelas mayoritas bergeser. Akurasi saja tidak cukup; lihat juga recall dan F1.", icon=":material/info:")
        stored = d["cv"]["summary"].get("mean_accuracy")
        st.caption("Dihitung langsung dari dataset asli dengan pipeline yang sama (IQR clip → log1p → Min-Max, parameter dipelajari dari data training tiap fold)."
                   + (f" Akurasi 5-Fold tersimpan di analitik: {pct(stored, 2)}; selisih kecil dapat terjadi karena pembagian fold berbeda." if stored is not None else ""))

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