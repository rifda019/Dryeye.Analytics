"""Unggah dataset dari komputer: baca (.xlsx/.xls/.csv), validasi skema, jalankan pipeline ml/run_pipeline.py.
Logika perhitungan memakai skrip pipeline yang sama dengan hasil bawaan (tidak ada rumus baru)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "ml" / "run_pipeline.py"
TEMPLATE_XLSX = ROOT / "ml" / "data" / "Dry_Eye_Dataset.xlsx"

_REF = json.loads((ROOT / "data" / "raw.json").read_text(encoding="utf-8"))["columns"]
REQUIRED = list(_REF)                                   # 25 fitur + 1 target, urutan asli
TARGET = "Dry Eye Disease"
NUMERIC = ['Age', 'Sleep duration', 'Sleep quality', 'Stress level', 'Heart rate', 'Daily steps', 'Physical activity',
           'Height', 'Weight', 'Average screen time']
BINARY_YN = [c for c in REQUIRED if c not in NUMERIC and c not in ("Gender", "Blood pressure")]  # 13 fitur + target
MIN_ROWS, MIN_PER_CLASS = 200, 30


class UploadError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def signature(name: str, data: bytes) -> str:
    return f"{name}:{len(data)}:{hashlib.md5(data).hexdigest()}"


def read_table(name: str, data: bytes) -> pd.DataFrame:
    low = name.lower()
    try:
        if low.endswith((".xlsx", ".xls")):
            return pd.read_excel(BytesIO(data))
        if low.endswith(".csv"):
            try:
                df = pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="latin-1")
            return df
    except Exception as e:  # noqa: BLE001
        raise UploadError([f"File tidak dapat dibaca: {e}"]) from e
    raise UploadError(["Format file harus .xlsx, .xls, atau .csv"])


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Mengembalikan (dataframe bersih berurutan kolom asli, daftar peringatan). Melempar UploadError bila skema salah."""
    problems, warns = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise UploadError([f"Kolom wajib tidak ditemukan ({len(missing)}): {', '.join(missing)}. "
                           f"Dataset harus memiliki {len(REQUIRED) - 1} fitur + 1 target ('{TARGET}') dengan nama kolom yang sama persis."])
    extra = [c for c in df.columns if c not in REQUIRED]
    if extra:
        warns.append(f"{len(extra)} kolom tambahan diabaikan: {', '.join(extra)}")
    df = df[REQUIRED]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().where(df[c].notna(), None)
    for c in NUMERIC:
        conv = pd.to_numeric(df[c], errors="coerce")
        bad = int((conv.isna() & df[c].notna()).sum())
        if bad:
            problems.append(f"Kolom '{c}' memiliki {bad} nilai non-angka")
        df[c] = conv
    for c in BINARY_YN:
        bad = df[c].notna() & ~df[c].isin(["Y", "N"])
        if bad.any():
            problems.append(f"Kolom '{c}' harus berisi Y/N (ditemukan nilai lain pada {int(bad.sum())} baris, contoh: {df.loc[bad, c].iloc[0]!r})")
    bad = df["Gender"].notna() & ~df["Gender"].isin(["M", "F"])
    if bad.any():
        problems.append(f"Kolom 'Gender' harus berisi M/F (contoh nilai salah: {df.loc[bad, 'Gender'].iloc[0]!r})")
    bpv = df["Blood pressure"]
    bad = bpv.isna() | ~bpv.astype(str).str.match(r"^\d{2,3}/\d{2,3}$")
    if bad.any():
        problems.append(f"Kolom 'Blood pressure' harus berformat 'sistolik/diastolik' seperti 137/89 (salah pada {int(bad.sum())} baris)")
    if df[TARGET].isna().any():
        problems.append(f"Kolom target '{TARGET}' tidak boleh kosong")
    if len(df) < MIN_ROWS:
        problems.append(f"Jumlah baris minimal {MIN_ROWS} untuk 5-Fold Cross Validation + SMOTE (file ini {len(df)} baris)")
    elif not problems:
        vc = df[TARGET].value_counts()
        if len(vc) < 2 or vc.min() < MIN_PER_CLASS:
            problems.append(f"Setiap kelas target minimal {MIN_PER_CLASS} baris (Y/N = {dict(vc)})")
    if problems:
        raise UploadError(problems)
    if int(df.isna().sum().sum()):
        warns.append(f"Terdapat {int(df.isna().sum().sum())} sel kosong; tahap Missing Value pada pipeline akan menanganinya.")
    return df.reset_index(drop=True), warns


def load_pipeline():
    """Impor ml/run_pipeline.py (butuh scikit-learn, scipy, imbalanced-learn)."""
    if "dryeye_pipeline" in sys.modules:
        return sys.modules["dryeye_pipeline"]
    spec = importlib.util.spec_from_file_location("dryeye_pipeline", PIPELINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dryeye_pipeline"] = mod
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:
        sys.modules.pop("dryeye_pipeline", None)
        raise UploadError([f"Library pipeline belum terpasang ({e}). Jalankan: pip install -r requirements.txt"]) from e
    return mod


def run_pipeline(df: pd.DataFrame, source_name: str, progress=None) -> dict:
    mod = load_pipeline()
    res = mod.compute(df, progress=progress, source_name=source_name)
    raw_df = pd.DataFrame(res["raw"]["rows"], columns=res["raw"]["columns"])
    proc_df = pd.DataFrame(res["processed"]["rows"], columns=res["processed"]["columns"])
    return dict(name=source_name, analytics=res["analytics"], model=res["model"], raw=raw_df, processed=proc_df)
