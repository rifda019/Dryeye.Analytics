"""
Membaca Dry_Eye_Dataset.xlsx lalu MENGHITUNG SEMUA hasil yang ditampilkan dashboard:
profiling, statistik, korelasi, uji signifikansi, preprocessing, SMOTE,
AdaBoost (Decision Stump) 5-Fold CV, evaluasi, tree stump dan feature importance.

Output:
  raw.json         -> dataset asli (columns, rows)
  processed.json   -> dataset hasil preprocessing (columns, rows)
  analytics.json   -> seluruh hasil perhitungan

"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

ROOT = Path(__file__).resolve().parent
XLSX = ROOT / "data" / "Dry_Eye_Dataset.xlsx"
OUT = ROOT.parent / "data"   
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- konfigurasi
RANDOM_STATE = 42
N_ESTIMATORS = 50
N_FOLDS = 5
MAX_DEPTH = 1
SMOTE_K = 5
TARGET = "Dry Eye Disease"
SIG_ALPHA = 0.05

NUM_BASE = ["Age", "Sleep duration", "Sleep quality", "Stress level", "Heart rate",
            "Daily steps", "Physical activity", "Height", "Weight", "Average screen time"]
NUM_FEATS = NUM_BASE + ["Systolic", "Diastolic"]            
BIN_CATS = ["Sleep disorder", "Wake up during night", "Feel sleepy during day",
            "Caffeine consumption", "Alcohol consumption", "Smoking", "Medical issue",
            "Ongoing medication", "Smart device before bed", "Blue-light filter",
            "Discomfort Eye-strain", "Redness in eye", "Itchiness/Irritation in eye"]
CAT_FEATS = ["Gender"] + BIN_CATS


def r(x, n=4):
    if x is None:
        return None
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, n)


def five(s: pd.Series):
    q1, med, q3 = s.quantile([.25, .5, .75])
    iqr = q3 - q1
    lo_w = s[s >= q1 - 1.5 * iqr].min()
    hi_w = s[s <= q3 + 1.5 * iqr].max()
    return dict(min=r(s.min()), whisker_low=r(lo_w), q1=r(q1), median=r(med), q3=r(q3),
                whisker_high=r(hi_w), max=r(s.max()))


def hist(s: pd.Series, bins=20, rng=None):
    counts, edges = np.histogram(s, bins=bins, range=rng)
    return [dict(x0=r(edges[i]), x1=r(edges[i + 1]), count=int(counts[i])) for i in range(bins)]


def kde_curve(s: pd.Series, lo, hi, points=60):
    if s.nunique() < 2:
        return []
    k = stats.gaussian_kde(s.values)
    xs = np.linspace(lo, hi, points)
    return [dict(x=r(x), y=r(y, 6)) for x, y in zip(xs, k(xs))]


def preview(df: pd.DataFrame, cols, n=6):
    return [{c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for c, v in row.items()}
            for row in df[cols].head(n).to_dict("records")]


def metrics_from_cm(tp, tn, fp, fn):
    tot = tp + tn + fp + fn
    acc = (tp + tn) / tot if tot else 0
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    spec = tn / (tn + fp) if tn + fp else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    npv = tn / (tn + fn) if tn + fn else 0
    return dict(accuracy=r(acc), precision=r(prec), recall=r(rec), f1=r(f1),
                specificity=r(spec), sensitivity=r(rec), npv=r(npv))


def cramers_v(ct: np.ndarray):
    chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.sum()
    k = min(ct.shape) - 1
    return chi2, p, dof, math.sqrt(chi2 / (n * k)) if n * k else 0.0


def compute(raw: pd.DataFrame, progress=None, source_name: str | None = None):
    t0 = time.time()
    n_rows, n_cols_raw = raw.shape

    def log(m):
        print(f"  [{time.time()-t0:5.1f}s] {m}")
        if progress:
            progress(m)

    # ------------------------------------------------------------ 1. RAW EXPORT
    raw_out = raw.copy()
    raw_json = dict(columns=list(raw_out.columns), rows=raw_out.values.tolist())

    # ------------------------------------------------------------ 2. PROFILING
    missing_per_col = raw.isna().sum()
    dups = int(raw.duplicated().sum())
    total_missing = int(missing_per_col.sum())
    completeness = 100 * (1 - total_missing / (n_rows * n_cols_raw))
    profiling = []
    for c in raw.columns:
        is_num = pd.api.types.is_numeric_dtype(raw[c])
        profiling.append(dict(
            feature=c, dtype=str(raw[c].dtype).replace("str", "object"),
            attribute_type="Numerical" if is_num and c != TARGET else "Categorical",
            unique=int(raw[c].nunique()), missing=int(missing_per_col[c]),
            missing_pct=r(100 * missing_per_col[c] / n_rows, 2),
            status="Complete" if missing_per_col[c] == 0 else "Has Missing",
            role="Target" if c == TARGET else "Feature"))

    # ------------------------------------------------------------ 3. PREPROCESSING
    df = raw.copy()
    steps = []
    s_raw_cols = list(df.columns)

    # 3.1 Target conversion
    df["Target_Original"] = df[TARGET]
    df[TARGET] = df[TARGET].map({"Y": 1, "N": -1}).astype(int)
    steps.append(dict(key="target", title="Target Conversion", status="done",
        description="Kolom target 'Dry Eye Disease' dikonversi ke polaritas label: Y = +1 (Dry Eye) dan N = -1 (No Dry Eye).",
        rows=n_rows, cols=n_cols_raw, mapping=[dict(source="Y", target=1), dict(source="N", target=-1)],
        before_counts={"Y": int((raw[TARGET] == "Y").sum()), "N": int((raw[TARGET] == "N").sum())},
        after_counts={"+1": int((df[TARGET] == 1).sum()), "-1": int((df[TARGET] == -1).sum())},
        preview_cols=["Dry Eye Disease"],
        preview_before=preview(raw, [TARGET]), preview_after=preview(df, [TARGET])))
    df = df.drop(columns=["Target_Original"])

    # 3.2 Blood pressure
    bp = df["Blood pressure"].str.split("/", expand=True).astype(int)
    df["Systolic"], df["Diastolic"] = bp[0], bp[1]
    bp_pos = list(df.columns).index("Blood pressure")
    cols = list(df.columns)
    cols.remove("Systolic"); cols.remove("Diastolic")
    cols[bp_pos:bp_pos + 1] = ["Systolic", "Diastolic"]
    df = df[cols]
    steps.append(dict(key="bp", title="Blood Pressure Extraction", status="done",
        description="Kolom 'Blood pressure' berformat 'sistolik/diastolik' dipisah menjadi dua kolom numerik: Systolic dan Diastolic. Kolom asli dihapus.",
        rows=n_rows, cols=len(df.columns),
        preview_before=preview(raw, ["Blood pressure"]),
        preview_after=preview(pd.concat([raw[["Blood pressure"]], df[["Systolic", "Diastolic"]]], axis=1),
                              ["Blood pressure", "Systolic", "Diastolic"]),
        preview_cols=["Blood pressure", "Systolic", "Diastolic"],
        change="1 kolom (Blood pressure) -> 2 kolom (Systolic, Diastolic)",
        stats=dict(systolic_min=int(df.Systolic.min()), systolic_max=int(df.Systolic.max()),
                   diastolic_min=int(df.Diastolic.min()), diastolic_max=int(df.Diastolic.max()))))

    # 3.3 Binary encoding + gender
    bin_map = {"Y": 1, "N": 0}
    for c in BIN_CATS:
        df[c] = df[c].map(bin_map).astype(int)
    steps.append(dict(key="binary", title="Binary Categorical Encoding", status="done",
        description=f"{len(BIN_CATS)} fitur kategorikal biner (Y/N) dikonversi menjadi numerik: Y = 1, N = 0.",
        rows=n_rows, cols=len(df.columns), features=BIN_CATS,
        mapping=[dict(source="Y", target=1), dict(source="N", target=0)],
        preview_cols=BIN_CATS[:4], preview_before=preview(raw, BIN_CATS[:4]),
        preview_after=preview(df, BIN_CATS[:4]),
        change=f"{len(BIN_CATS)} kolom object -> int (0/1)"))
    df["Gender"] = df["Gender"].map({"M": 1, "F": 0}).astype(int)
    steps.append(dict(key="gender", title="Gender Encoding", status="done",
        description="Gender dikonversi menjadi numerik: M (Male) = 1 dan F (Female) = 0.",
        rows=n_rows, cols=len(df.columns), mapping=[dict(source="M", target=1), dict(source="F", target=0)],
        preview_cols=["Gender"], preview_before=preview(raw, ["Gender"]), preview_after=preview(df, ["Gender"]),
        change="1 kolom object -> int (0/1)",
        before_counts={k: int(v) for k, v in raw.Gender.value_counts().items()},
        after_counts={str(k): int(v) for k, v in df.Gender.value_counts().items()}))

    # 3.4 Missing value handling  (strategi: median untuk numerik, modus untuk biner; hanya dijalankan jika ada missing)
    miss_before = int(df.isna().sum().sum())
    for c in df.columns:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median() if c in NUM_FEATS else df[c].mode()[0])
    miss_after = int(df.isna().sum().sum())
    steps.append(dict(key="missing", title="Missing Value Handling", status="done" if miss_before == 0 else "applied",
        description=("Pengecekan nilai kosong pada seluruh kolom. Strategi yang disiapkan: median untuk fitur numerik dan modus untuk fitur biner. "
                     + ("Tidak ditemukan missing value sehingga tidak ada imputasi yang dijalankan." if miss_before == 0
                        else "Imputasi dijalankan pada kolom yang memiliki missing value.")),
        rows=n_rows, cols=len(df.columns), missing_before=miss_before, missing_after=miss_after,
        features_with_missing=[c for c in raw.columns if missing_per_col[c] > 0],
        strategy="Median (numerik) / Modus (biner)", applied=miss_before > 0,
        per_feature=[dict(feature=c, before=int(missing_per_col.get(c, 0)), after=0) for c in raw.columns if c != "Blood pressure"],
        change="Tidak ada data yang diubah" if miss_before == 0 else f"{miss_before} nilai diimputasi"))

    # 3.5 Outlier handling (IQR winsorizing / clipping)
    before_out = df[NUM_FEATS].copy()
    outliers = []
    for c in NUM_FEATS:
        q1, q3 = df[c].quantile(.25), df[c].quantile(.75)
        iqr = q3 - q1
        lb, ub = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((df[c] < lb) | (df[c] > ub)).sum())
        outliers.append(dict(feature=c, q1=r(q1), q3=r(q3), iqr=r(iqr), lower=r(lb), upper=r(ub),
                             outliers=cnt, pct=r(100 * cnt / n_rows, 3),
                             box_before=five(before_out[c])))
        df[c] = df[c].clip(lb, ub)
        outliers[-1]["box_after"] = five(df[c])
    total_out = sum(o["outliers"] for o in outliers)
    steps.append(dict(key="outlier", title="Outlier Handling", status="done",
        description="Deteksi outlier dengan metode IQR (Q1 - 1.5*IQR, Q3 + 1.5*IQR) pada 12 fitur numerik. Nilai di luar batas akan di-clip ke batas (winsorizing).",
        rows=n_rows, cols=len(df.columns), total_outliers=total_out,
        change=("Tidak ditemukan outlier; data tidak berubah" if total_out == 0 else f"{total_out} nilai di-clip"),
        preview_cols=["Age", "Heart rate", "Daily steps"],
        preview_before=preview(before_out, ["Age", "Heart rate", "Daily steps"]),
        preview_after=preview(df, ["Age", "Heart rate", "Daily steps"])))

    # 3.6 Log1p
    before_log = df[NUM_FEATS].copy()
    logs = []
    for c in NUM_FEATS:
        logs.append(dict(feature=c, skew_before=r(stats.skew(before_log[c]), 4),
                         hist_before=hist(before_log[c], 15)))
    for c in NUM_FEATS:
        df[c] = np.log1p(df[c])
    for l in logs:
        l["skew_after"] = r(stats.skew(df[l["feature"]]), 4)
        l["hist_after"] = hist(df[l["feature"]], 15)
        l["mean_before"] = r(before_log[l["feature"]].mean()); l["mean_after"] = r(df[l["feature"]].mean())
        l["min_after"] = r(df[l["feature"]].min()); l["max_after"] = r(df[l["feature"]].max())
    steps.append(dict(key="log", title="Log Transformation", status="done",
        description="Transformasi log1p (log(1 + x)) diterapkan pada 12 fitur numerik untuk menstabilkan skala dan mengurangi pengaruh nilai besar.",
        rows=n_rows, cols=len(df.columns), change="x -> log(1 + x) pada 12 fitur numerik",
        preview_cols=["Age", "Daily steps", "Physical activity"],
        preview_before=preview(before_log, ["Age", "Daily steps", "Physical activity"]),
        preview_after=preview(df, ["Age", "Daily steps", "Physical activity"])))

    # 3.7 Min-Max scaling
    before_sc = df[NUM_FEATS].copy()
    scaling = []
    for c in NUM_FEATS:
        mn, mx = before_sc[c].min(), before_sc[c].max()
        scaling.append(dict(feature=c, min_before=r(mn, 5), max_before=r(mx, 5), range_before=r(mx - mn, 5),
                            hist_before=hist(before_sc[c], 15)))
        df[c] = (df[c] - mn) / (mx - mn)
        scaling[-1].update(min_after=r(df[c].min()), max_after=r(df[c].max()), hist_after=hist(df[c], 15, (0, 1)),
                           log_min=mn, log_max=mx)
    steps.append(dict(key="scaling", title="Min-Max Scaling", status="done",
        description="Seluruh fitur numerik dinormalisasi ke rentang [0, 1] dengan rumus (x - min) / (max - min).",
        rows=n_rows, cols=len(df.columns), change="12 fitur numerik -> rentang [0, 1]",
        preview_cols=["Age", "Daily steps", "Physical activity"],
        preview_before=preview(before_sc, ["Age", "Daily steps", "Physical activity"]),
        preview_after=preview(df, ["Age", "Daily steps", "Physical activity"])))

    steps.append(dict(key="label", title="Label Encoding", status="skipped",
        description="Tidak digunakan. Seluruh fitur kategorikal bersifat biner (Y/N, M/F) sehingga cukup di-encode dengan mapping 0/1 di atas.",
        rows=n_rows, cols=len(df.columns), change="Tidak ada perubahan"))

    FEATURES = [c for c in df.columns if c != TARGET]
    X = df[FEATURES].values.astype(float)
    y = df[TARGET].values.astype(int)
    steps.append(dict(key="prep", title="Data Preparation", status="done",
        description=f"Dataset dipisah menjadi matriks fitur X ({len(FEATURES)} fitur) dan vektor target y (+1 / -1). Evaluasi dilakukan dengan Stratified {N_FOLDS}-Fold Cross Validation.",
        rows=n_rows, cols=len(df.columns), features=len(FEATURES),
        preview_cols=FEATURES[:4] + [TARGET], preview_before=None, preview_after=preview(df, FEATURES[:4] + [TARGET]),
        change=f"X: {X.shape}, y: {y.shape}"))
    log("preprocessing selesai")

    # ------------------------------------------------------------ 4. DESCRIPTIVE STATS
    base = raw.copy()
    base[["Systolic", "Diastolic"]] = raw["Blood pressure"].str.split("/", expand=True).astype(int).values
    base["Target"] = raw[TARGET]
    tgt_y = base["Target"] == "Y"

    numeric_stats = {}
    for c in NUM_FEATS:
        s = base[c].astype(float)
        lo, hi = float(s.min()), float(s.max())
        bins = 20
        edges = np.linspace(lo, hi, bins + 1)
        hy, _ = np.histogram(s[tgt_y], bins=edges); hn, _ = np.histogram(s[~tgt_y], bins=edges)
        ha, _ = np.histogram(s, bins=edges)
        numeric_stats[c] = dict(
            mean=r(s.mean()), median=r(s.median()), std=r(s.std(ddof=1)), min=r(lo), max=r(hi),
            q1=r(s.quantile(.25)), q3=r(s.quantile(.75)), skew=r(stats.skew(s)), kurtosis=r(stats.kurtosis(s)),
            sum=r(s.sum(), 2), count=int(s.count()),
            hist=[dict(x0=r(edges[i]), x1=r(edges[i + 1]), mid=r((edges[i] + edges[i + 1]) / 2),
                       count=int(ha[i]), y=int(hy[i]), n=int(hn[i])) for i in range(bins)],
            kde=kde_curve(s, lo, hi))
    categorical_stats = {}
    for c in CAT_FEATS + ["Target"]:
        vc = base[c].value_counts()
        ct = pd.crosstab(base[c], base["Target"])
        categorical_stats[c] = dict(
            values=[dict(value=str(k), count=int(v), pct=r(100 * v / n_rows, 2),
                         y=int(ct.loc[k, "Y"]) if "Y" in ct.columns else 0,
                         n=int(ct.loc[k, "N"]) if "N" in ct.columns else 0) for k, v in vc.items()])
    for c in categorical_stats:
        for v in categorical_stats[c]["values"]:
            tot = v["y"] + v["n"]
            v["y_row_pct"] = r(100 * v["y"] / tot, 2) if tot else 0
            v["n_row_pct"] = r(100 * v["n"] / tot, 2) if tot else 0
    # untuk fitur ordinal numerik (Sleep quality / Stress level) berikan crosstab 
    ordinal_stats = {}
    for c in ["Sleep quality", "Stress level"]:
        ct = pd.crosstab(base[c], base["Target"])
        ordinal_stats[c] = [dict(value=str(k), y=int(ct.loc[k, "Y"]), n=int(ct.loc[k, "N"]),
                                 count=int(ct.loc[k].sum()),
                                 y_row_pct=r(100 * ct.loc[k, "Y"] / ct.loc[k].sum(), 2)) for k in ct.index]
    log("statistik deskriptif selesai")

    #  5. KORELASI & SIGNIFIKANSI
    enc = df.copy()  # gunakan data numerik (biner & target ter-encode) untuk korelasi; skala tidak mengubah Pearson/Spearman
    # korelasi pada data ter-encode non-skala agar mudah diinterpretasi
    corr_df = base[NUM_FEATS].astype(float).copy()
    for c in CAT_FEATS:
        corr_df[c] = (base[c].map({"Y": 1, "N": 0, "M": 1, "F": 0})).astype(float)
    corr_df["Dry Eye Disease"] = (base["Target"] == "Y").astype(float)
    cfeats = list(corr_df.columns)
    pear = corr_df.corr(method="pearson")
    spear = corr_df.corr(method="spearman")
    sig_rows = []
    for i in range(len(cfeats)):
        for j in range(i + 1, len(cfeats)):
            a, b = cfeats[i], cfeats[j]
            pr, pp = stats.pearsonr(corr_df[a], corr_df[b])
            sr, sp = stats.spearmanr(corr_df[a], corr_df[b])
            sig_rows.append(dict(f1=a, f2=b, pearson_r=r(pr, 5), pearson_p=float(pp), spearman_rho=r(sr, 5),
                                 spearman_p=float(sp), significant=bool(pp < SIG_ALPHA or sp < SIG_ALPHA),
                                 pearson_sig=bool(pp < SIG_ALPHA), spearman_sig=bool(sp < SIG_ALPHA)))
    n_sig = sum(s["significant"] for s in sig_rows)
    correlation = dict(features=cfeats,
                       pearson=[[r(v, 5) for v in row] for row in pear.values.tolist()],
                       spearman=[[r(v, 5) for v in row] for row in spear.values.tolist()],
                       significance=sig_rows, alpha=SIG_ALPHA, n_pairs=len(sig_rows), n_significant=n_sig)
    log(f"korelasi selesai ({len(sig_rows)} pasangan, {n_sig} signifikan)")

    # chi-square & Cramer's V
    cat_for_chi = CAT_FEATS + ["Dry Eye Disease"]
    chi_rows = []
    cat_base = base[CAT_FEATS].copy(); cat_base["Dry Eye Disease"] = base["Target"]
    for i in range(len(cat_for_chi)):
        for j in range(i + 1, len(cat_for_chi)):
            a, b = cat_for_chi[i], cat_for_chi[j]
            ct = pd.crosstab(cat_base[a], cat_base[b]).values
            chi2, p, dof, v = cramers_v(ct)
            chi_rows.append(dict(f1=a, f2=b, chi2=r(chi2, 4), p=float(p), dof=int(dof), cramers_v=r(v, 5),
                                 significant=bool(p < SIG_ALPHA)))
    chi_target = sorted([c for c in chi_rows if c["f2"] == "Dry Eye Disease"], key=lambda z: -z["cramers_v"])

    # agregasi numerik
    aggregation = [dict(feature=c, sum=r(base[c].sum(), 2), count=int(base[c].count()), average=r(base[c].mean(), 4),
                        max=r(base[c].max(), 4), min=r(base[c].min(), 4)) for c in NUM_FEATS]
    log("chi-square & agregasi selesai")

    # ------------------------------------------------------------ 6. SMOTE (dataset penuh - demonstrasi)
    cnt_before = {"+1": int((y == 1).sum()), "-1": int((y == -1).sum())}
    sm_full = SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_K)
    X_bal, y_bal = sm_full.fit_resample(X, y)
    cnt_after = {"+1": int((y_bal == 1).sum()), "-1": int((y_bal == -1).sum())}
    n_synth = len(y_bal) - len(y)
    synth_idx = np.arange(len(y), len(y_bal))
    synth_preview = []
    for k in synth_idx[:8]:
        row = {f: r(X_bal[k, i], 4) for i, f in enumerate(FEATURES[:5])}
        row["Dry Eye Disease"] = int(y_bal[k]); synth_preview.append(row)
    smote = dict(params=dict(sampling_strategy="auto (minority -> majority)", k_neighbors=SMOTE_K,
                             random_state=RANDOM_STATE, library=f"imbalanced-learn"),
                 before=cnt_before, after=cnt_after, samples_before=int(len(y)), samples_after=int(len(y_bal)),
                 synthetic=int(n_synth), synthetic_class="-1 (N / No Dry Eye)",
                 imbalance_ratio_before=r(cnt_before["+1"] / cnt_before["-1"], 4),
                 imbalance_ratio_after=r(cnt_after["+1"] / cnt_after["-1"], 4),
                 synthetic_preview=synth_preview, preview_cols=FEATURES[:5] + ["Dry Eye Disease"],
                 applied=True,
                 note=("SMOTE dijalankan pada dataset penuh hanya untuk visualisasi keseimbangan kelas. "
                       "Pada Cross Validation, SMOTE hanya diterapkan pada data TRAINING di setiap fold "
                       "(data testing tidak disentuh) untuk mencegah data leakage."))

    # ------------------------------------------------------------ 7. ADABOOST 5-FOLD CV
    def make_pipe():
        return ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_K)),
            ("ada", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=MAX_DEPTH),
                                       n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)),
        ])

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_assign = np.zeros(n_rows, dtype=int)
    oof_pred = np.zeros(n_rows, dtype=int)
    oof_score = np.zeros(n_rows)
    oof_prob = np.zeros(n_rows)
    cv_folds, ada_rounds, fold_cms = [], [], []
    fold_importances = []
    for f, (tr, te) in enumerate(skf.split(X, y), start=1):
        fold_assign[te] = f
        pipe = make_pipe().fit(X[tr], y[tr])
        ada = pipe.named_steps["ada"]
        pr_te = pipe.predict(X[te]); pr_tr = pipe.predict(X[tr])
        oof_pred[te] = pr_te
        proba = pipe.predict_proba(X[te])
        oof_prob[te] = proba[:, 1]                      # P(+1)
        oof_score[te] = pipe.decision_function(X[te])
        tp = int(((pr_te == 1) & (y[te] == 1)).sum()); tn = int(((pr_te == -1) & (y[te] == -1)).sum())
        fp = int(((pr_te == 1) & (y[te] == -1)).sum()); fn = int(((pr_te == -1) & (y[te] == 1)).sum())
        m = metrics_from_cm(tp, tn, fp, fn)
        ytr = y[tr]
        cv_folds.append(dict(fold=f, train_count=int(len(tr)), test_count=int(len(te)),
            train_pos=int((ytr == 1).sum()), train_neg=int((ytr == -1).sum()),
            train_after_smote=int(2 * (ytr == 1).sum()),
            test_pos=int((y[te] == 1).sum()), test_neg=int((y[te] == -1).sum()),
            train_accuracy=r((pr_tr == ytr).mean()), test_accuracy=m["accuracy"],
            precision=m["precision"], recall=m["recall"], f1=m["f1"], specificity=m["specificity"],
            tp=tp, tn=tn, fp=fp, fn=fn))
        n_fit = len(ada.estimators_)
        for k in range(n_fit):
            st = ada.estimators_[k].tree_
            ada_rounds.append(dict(fold=f, round=k + 1, error=r(ada.estimator_errors_[k], 6),
                                   alpha=r(ada.estimator_weights_[k], 6),
                                   feature=FEATURES[int(st.feature[0])]))
        fold_importances.append(ada.feature_importances_)
        log(f"fold {f}: test acc {m['accuracy']:.4f}")

    tp = int(((oof_pred == 1) & (y == 1)).sum()); tn = int(((oof_pred == -1) & (y == -1)).sum())
    fp = int(((oof_pred == 1) & (y == -1)).sum()); fn = int(((oof_pred == -1) & (y == 1)).sum())
    overall = metrics_from_cm(tp, tn, fp, fn)
    accs = [f["test_accuracy"] for f in cv_folds]
    cv_summary = dict(mean_accuracy=r(np.mean(accs)), std_accuracy=r(np.std(accs, ddof=0)),
                      min_accuracy=r(min(accs)), max_accuracy=r(max(accs)),
                      best_fold=int(np.argmax(accs) + 1), worst_fold=int(np.argmin(accs) + 1),
                      mean_train_accuracy=r(np.mean([f["train_accuracy"] for f in cv_folds])),
                      consistency=r(1 - (max(accs) - min(accs)), 4),
                      baseline_majority=r(max(cnt_before.values()) / n_rows))

    # prediction analysis
    conf = np.maximum(oof_prob, 1 - oof_prob)
    correct = oof_pred == y
    conf_bins = []
    for lo in np.arange(0.5, 1.0, 0.05):
        hi = lo + 0.05
        mk = (conf >= lo) & (conf < hi + (1e-9 if hi >= 1 else 0))
        conf_bins.append(dict(range=f"{lo:.2f}-{hi:.2f}", correct=int((mk & correct).sum()),
                              incorrect=int((mk & ~correct).sum())))
    pred_sample = [dict(idx=int(i + 1), fold=int(fold_assign[i]), actual=int(y[i]), predicted=int(oof_pred[i]),
                        confidence=r(conf[i], 4), correct=bool(correct[i])) for i in range(300)]
    prediction = dict(correct=int(correct.sum()), incorrect=int((~correct).sum()),
                      mean_confidence=r(conf.mean()), mean_conf_correct=r(conf[correct].mean()),
                      mean_conf_incorrect=r(conf[~correct].mean()), conf_bins=conf_bins, sample=pred_sample,
                      actual_pos=int((y == 1).sum()), actual_neg=int((y == -1).sum()),
                      pred_pos=int((oof_pred == 1).sum()), pred_neg=int((oof_pred == -1).sum()))
    log("cross validation selesai")

    # ------------------------------------------------------------ 8. FINAL MODEL (dataset penuh + SMOTE) -> stump & importance
    final = make_pipe().fit(X, y)
    fada = final.named_steps["ada"]
    # inverse transform threshold ke satuan asli
    sc = {s["feature"]: s for s in scaling}
    def to_original(feat, thr):
        if feat in sc:
            v = thr * (sc[feat]["log_max"] - sc[feat]["log_min"]) + sc[feat]["log_min"]
            return float(np.expm1(v))
        return float(thr)
    stumps = []
    for k, est in enumerate(fada.estimators_):
        t = est.tree_
        feat = FEATURES[int(t.feature[0])]
        thr = float(t.threshold[0])
        left = int(t.children_left[0]); right = int(t.children_right[0])
        def node(i):
            val = t.value[i][0]
            val = val / val.sum()
            cls = int(est.classes_[int(np.argmax(val))])
            return dict(samples=int(t.n_node_samples[i]), weighted_samples=r(t.weighted_n_node_samples[i], 3),
                        value=[r(val[0], 4), r(val[1], 4)], gini=r(t.impurity[i], 4), predicted=cls)
        stumps.append(dict(round=k + 1, feature=feat, threshold_scaled=r(thr, 5),
                           threshold_original=r(to_original(feat, thr), 3),
                           is_binary=feat in CAT_FEATS, error=r(fada.estimator_errors_[k], 6),
                           alpha=r(fada.estimator_weights_[k], 6),
                           root=node(0), left=node(left), right=node(right)))
    imp = fada.feature_importances_
    fold_imp = np.mean(fold_importances, axis=0)
    feat_counts = pd.Series([s["feature"] for s in stumps]).value_counts().to_dict()
    fi = sorted([dict(feature=f, importance=r(imp[i], 6), cv_mean_importance=r(fold_imp[i], 6),
                      stump_count=int(feat_counts.get(f, 0)),
                      type="Numerical" if f in NUM_FEATS else "Categorical") for i, f in enumerate(FEATURES)],
                key=lambda d: -d["importance"])
    for i, d in enumerate(fi, 1):
        d["rank"] = i
    log("final model selesai")

    # ------------------------------------------------------------ 9. PROCESSED EXPORT
    proc = df.copy()
    proc["cv_test_fold"] = fold_assign
    proc_cols = list(proc.columns)
    rows_p = np.round(proc.values.astype(float), 5).tolist()
    # int-kan kolom integer agar JSON ringkas
    int_cols = [i for i, c in enumerate(proc_cols) if c in CAT_FEATS or c in (TARGET, "cv_test_fold")]
    for row in rows_p:
        for i in int_cols:
            row[i] = int(row[i])
    processed_json = dict(columns=proc_cols, rows=rows_p)


    # ------------------------------------------------------------ 9b. MODEL EXPORT (untuk halaman Prediksi di dashboard)
    raw_feat_order = FEATURES
    sc_params = {sc_["feature"]: dict(log_min=float(sc_["log_min"]), log_max=float(sc_["log_max"])) for sc_ in scaling}
    clip = {o["feature"]: dict(lower=float(o["lower"]), upper=float(o["upper"])) for o in outliers}
    stump_export = []
    for k, est in enumerate(fada.estimators_):
        t = est.tree_
        lv = est.classes_[int(np.argmax(t.value[int(t.children_left[0])][0]))]
        rv = est.classes_[int(np.argmax(t.value[int(t.children_right[0])][0]))]
        stump_export.append(dict(f=int(t.feature[0]), thr=float(t.threshold[0]), left=int(lv), right=int(rv),
                                 alpha=float(fada.estimator_weights_[k])))
    # contoh paritas: prediksi sklearn untuk 300 baris data mentah (agar frontend dapat diverifikasi)
    par_idx = np.arange(0, n_rows, n_rows // 300)[:300]
    par_scores = final.decision_function(X[par_idx]); par_prob = final.predict_proba(X[par_idx])[:, 1]
    model_export = dict(
        features=raw_feat_order, scaling=sc_params, clip=clip, stumps=stump_export,
        alpha_sum=float(np.sum(fada.estimator_weights_)),
        parity=dict(rows=[int(i) for i in par_idx], decision=[float(v) for v in par_scores], proba_pos=[float(v) for v in par_prob],
                    pred=[int(v) for v in final.predict(X[par_idx])]),
        trained_on=f"{len(y_bal)} sampel (dataset penuh + SMOTE)")

    # ------------------------------------------------------------ 10. ANALYTICS PAYLOAD
    ty = int((raw[TARGET] == "Y").sum()); tn_ = n_rows - ty
    fold_test_n = [f["test_count"] for f in cv_folds]
    payload = dict(
        meta=dict(app="DryEye Analytics", source_file=source_name or XLSX.name, generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                  total_rows=n_rows, raw_columns=n_cols_raw, processed_columns=len(df.columns),
                  features_after=len(FEATURES),
                  numerical_features=len(NUM_FEATS), categorical_features=len(CAT_FEATS),
                  numerical_raw=len([c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]),
                  categorical_raw=len([c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]),
                  missing_values=total_missing, duplicates=dups, completeness=r(completeness, 3),
                  train_per_fold=cv_folds[0]["train_count"], test_per_fold=cv_folds[0]["test_count"],
                  target_y=ty, target_n=tn_, smote_applied=True,
                  library_versions=dict(python=sys.version.split()[0],
                                        pandas=pd.__version__, numpy=np.__version__)),
        profiling=profiling, numeric_stats=numeric_stats, categorical_stats=categorical_stats,
        ordinal_stats=ordinal_stats, correlation=correlation,
        chi_square=dict(rows=chi_rows, target_ranking=chi_target, alpha=SIG_ALPHA),
        aggregation=aggregation,
        preprocessing=dict(steps=steps, outliers=outliers, log=logs, scaling=[{k: v for k, v in s.items() if k not in ("log_min", "log_max")} for s in scaling],
                           target_mapping={"Y": 1, "N": -1}, features=FEATURES),
        smote=smote,
        model=dict(algorithm="AdaBoost", sklearn_algorithm="SAMME", weak_learner="DecisionTreeClassifier",
                   max_depth=MAX_DEPTH, n_estimators=N_ESTIMATORS, learning_rate=1.0,
                   random_state=RANDOM_STATE, cv=f"Stratified {N_FOLDS}-Fold (shuffle=True)",
                   balancing=f"SMOTE (k_neighbors={SMOTE_K}) pada data training tiap fold",
                   sklearn_version=__import__("sklearn").__version__,
                   imblearn_version=__import__("imblearn").__version__),
        rounds=ada_rounds,
        cv=dict(folds=cv_folds, summary=cv_summary, overall_metrics=overall),
        evaluation=dict(confusion=dict(TP=tp, TN=tn, FP=fp, FN=fn), metrics=overall, prediction=prediction),
        stumps=stumps,
        feature_importance=dict(ranking=fi,
            config=(f"Model final: AdaBoost (SAMME) + Decision Stump (max_depth={MAX_DEPTH}), n_estimators={N_ESTIMATORS}, "
                    f"random_state={RANDOM_STATE}, dilatih pada SELURUH dataset ({n_rows} baris) yang sudah di-SMOTE "
                    f"({len(y_bal)} baris). Kolom 'cv_mean_importance' adalah rata-rata feature_importances_ dari 5 model fold.")),
    )
    return dict(raw=raw_json, processed=processed_json, analytics=payload, model=model_export)


def main():
    print("Membaca dataset ...")
    res = compute(pd.read_excel(XLSX))
    (OUT / "raw.json").write_text(json.dumps(res["raw"], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (OUT / "processed.json").write_text(json.dumps(res["processed"], separators=(",", ":")), encoding="utf-8")
    (OUT / "model.json").write_text(json.dumps(res["model"], separators=(",", ":")), encoding="utf-8")
    (OUT / "analytics.json").write_text(json.dumps(res["analytics"], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    payload = res["analytics"]
    cv_summary, tp, tn, fp, fn = payload["cv"]["summary"], *[payload["evaluation"]["confusion"][k] for k in ("TP", "TN", "FP", "FN")]
    print("\nSelesai. File di", OUT)
    for p in OUT.glob("*.json"):
        print(f"  {p.name}: {p.stat().st_size/1e6:.2f} MB")
    print(f"CV mean acc={cv_summary['mean_accuracy']:.4f} | baseline={cv_summary['baseline_majority']:.4f} | CM TP={tp} TN={tn} FP={fp} FN={fn}")


if __name__ == "__main__":
    main()
