"""Pemuat data: membaca file JSON asli di folder data/ (tanpa mengubah isinya)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RUN_HINT = "Jalankan: python ml/run_pipeline.py"


class DataLoadError(RuntimeError):
    pass


def _path(name: str) -> Path:
    p = DATA_DIR / name
    if not p.exists():
        raise DataLoadError(f"File data/{name} tidak ditemukan. {RUN_HINT}")
    return p


@st.cache_data(show_spinner=False)
def _read(name: str, mtime: float):
    # mtime ikut menjadi kunci cache sehingga data tidak stale bila file diganti
    with open(_path(name), encoding="utf-8") as f:
        return json.load(f)


def read_json(name: str):
    p = _path(name)
    return _read(name, p.stat().st_mtime)


def custom():
    """Data hasil unggahan pengguna (jika ada) — menggantikan file bawaan di data/."""
    return st.session_state.get("custom_data")


def load_analytics() -> dict:
    c = custom()
    return c["analytics"] if c else read_json("analytics.json")


def load_model() -> dict:
    c = custom()
    return c["model"] if c else read_json("model.json")


@st.cache_data(show_spinner=False)
def _table(name: str, mtime: float) -> pd.DataFrame:
    t = _read(name, mtime)
    return pd.DataFrame(t["rows"], columns=t["columns"])


def load_raw() -> pd.DataFrame:
    c = custom()
    if c:
        return c["raw"]
    p = _path("raw.json")
    return _table("raw.json", p.stat().st_mtime)


def load_processed() -> pd.DataFrame:
    c = custom()
    if c:
        return c["processed"]
    p = _path("processed.json")
    return _table("processed.json", p.stat().st_mtime)
