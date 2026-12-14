"""Hitungan fitur pada data MENTAH: 25 fitur + 1 target (Blood pressure masih 1 fitur gabungan 'sistolik/diastolik').
Setelah preprocessing Blood pressure dipisah menjadi Systolic & Diastolic -> 26 fitur."""
from __future__ import annotations


def summarize(d: dict) -> dict:
    prof = d["profiling"]
    feats = [x for x in prof if x["role"] != "Target"]
    bp = [x for x in feats if x["feature"] == "Blood pressure"]
    numeric = [x for x in feats if x["attribute_type"] == "Numerical"]
    categ = [x for x in feats if x["attribute_type"] != "Numerical" and x["feature"] != "Blood pressure"]
    n_num = len(numeric) + len(bp)          # Blood pressure dihitung sebagai 1 fitur numerik-gabungan
    return dict(features=len(feats), numeric=n_num, categorical=len(categ), target=len(prof) - len(feats),
                after=d["meta"]["features_after"], has_bp=bool(bp))
