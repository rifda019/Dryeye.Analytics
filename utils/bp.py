"""Blood pressure: 1 fitur asli 'sistolik/diastolik' -> 2 fitur (Systolic, Diastolic).
Modul ini menurunkan nilai pisahan LANGSUNG dari kolom asli dan memverifikasinya terhadap tabel hasil preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_bp(series: pd.Series) -> pd.DataFrame:
    parts = series.astype(str).str.strip().str.split("/", n=1, expand=True)
    return pd.DataFrame({"Systolic": pd.to_numeric(parts[0], errors="coerce"),
                         "Diastolic": pd.to_numeric(parts[1], errors="coerce")}, index=series.index)


def _scale(v: pd.Series, name: str, model: dict) -> np.ndarray:
    c, s = model["clip"][name], model["scaling"][name]
    x = np.log1p(np.clip(v.to_numpy(float), c["lower"], c["upper"]))
    return (x - s["log_min"]) / (s["log_max"] - s["log_min"])


def with_bp_columns(processed: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan 'Blood pressure (asli)', 'Systolic (hasil pisah)', 'Diastolic (hasil pisah)' di depan kolom skala."""
    if "Blood pressure" not in raw.columns or "Systolic" not in processed.columns or len(raw) != len(processed):
        return processed
    sp = split_bp(raw["Blood pressure"]).reset_index(drop=True)
    out = processed.reset_index(drop=True).copy()
    i = list(out.columns).index("Systolic")
    out.insert(i, "Blood pressure (asli)", raw["Blood pressure"].astype(str).to_numpy())
    out.insert(i + 1, "Systolic (hasil pisah)", sp["Systolic"].to_numpy())
    out.insert(i + 2, "Diastolic (hasil pisah)", sp["Diastolic"].to_numpy())
    out = out.rename(columns={"Systolic": "Systolic (skala 0–1)", "Diastolic": "Diastolic (skala 0–1)"})
    return out


def verify(raw: pd.DataFrame, processed: pd.DataFrame, model: dict, tol: float = 1e-4) -> dict:
    """Hitung ulang skala Systolic/Diastolic dari kolom Blood pressure asli lalu bandingkan dengan processed."""
    if "Blood pressure" not in raw.columns or len(raw) != len(processed):
        return dict(ok=False, checked=0, mismatch=0, note="Kolom/jumlah baris tidak cocok")
    sp = split_bp(raw["Blood pressure"])
    bad = 0
    for name in ("Systolic", "Diastolic"):
        exp = _scale(sp[name], name, model)
        got = processed[name].to_numpy(float)
        bad += int((np.abs(exp - got) > tol).sum() + np.isnan(exp).sum())
    return dict(ok=bad == 0, checked=len(raw) * 2, mismatch=bad, note="")
