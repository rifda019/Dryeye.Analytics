"""Uji logika murni (tanpa Streamlit): paritas prediksi dengan sklearn (data/model.json) dan konsistensi data.
Jalankan: python -m pytest tests -q   atau   python tests/test_logic.py"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.model_utils import predict, preprocess  # noqa: E402

D = ROOT / "data"


def _load(n):
    return json.loads((D / n).read_text(encoding="utf-8"))


def test_parity_with_sklearn():
    m, proc = _load("model.json"), _load("processed.json")
    cols = proc["columns"]
    idx = [cols.index(f) for f in m["features"]]
    par = m["parity"]
    for r, dec, pp, lab in zip(par["rows"], par["decision"], par["proba_pos"], par["pred"]):
        x = [proc["rows"][r][i] for i in idx]
        out = predict(m, x)
        assert out["label"] == lab
        assert abs(out["prob_pos"] - pp) < 1e-9


def test_raw_preprocess_matches_processed():
    m, raw, proc = _load("model.json"), _load("raw.json"), _load("processed.json")
    rc, pc = raw["columns"], proc["columns"]
    mism = 0
    for i in range(0, len(raw["rows"]), 97):
        row = dict(zip(rc, raw["rows"][i]))
        s, dd = str(row["Blood pressure"]).split("/")
        row["Systolic"], row["Diastolic"] = int(s), int(dd)
        x = preprocess(m, row)
        ref = [proc["rows"][i][pc.index(f)] for f in m["features"]]
        if max(abs(a - b) for a, b in zip(x, ref)) > 2e-5:
            mism += 1
    assert mism == 0


def test_cv_confusion_consistency():
    a = _load("analytics.json")
    cm = a["evaluation"]["confusion"]
    folds = a["cv"]["folds"]
    for k, f in zip(("TP", "TN", "FP", "FN"), ("tp", "tn", "fp", "fn")):
        assert cm[k] == sum(x[f] for x in folds)
    assert math.isclose((cm["TP"] + cm["TN"]) / sum(cm.values()), a["evaluation"]["metrics"]["accuracy"], abs_tol=1e-4)


def _tbl(name):
    import pandas as pd
    j = _load(name)
    return pd.DataFrame(j["rows"], columns=j["columns"])


def test_feature_counts_25_plus_target():
    from utils.feature_summary import summarize
    fs = summarize(_load("analytics.json"))
    assert (fs["features"], fs["target"], fs["numeric"], fs["categorical"], fs["after"]) == (25, 1, 11, 14, 26)


def test_blood_pressure_split_matches_processed():
    from utils.bp import split_bp, verify, with_bp_columns
    raw, pr, m = _tbl("raw.json"), _tbl("processed.json"), _load("model.json")
    sp = split_bp(raw["Blood pressure"])
    assert (raw["Blood pressure"].str.split("/").str[0].astype(int) == sp["Systolic"]).all()
    assert verify(raw, pr, m)["mismatch"] == 0
    assert "Systolic (hasil pisah)" in with_bp_columns(pr, raw).columns


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("OK", n)
