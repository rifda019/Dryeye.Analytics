"""Helper umum: ekspor, pemanggilan API Streamlit lintas-versi."""
from __future__ import annotations

import json
from io import BytesIO

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException


def _ver() -> tuple:
    out = []
    for p in st.__version__.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        out.append(int(digits or 0))
    return tuple(out)


# width="stretch" baru dikenal st.plotly_chart/st.button/st.dataframe pada Streamlit >= 1.50.
# Pada versi lebih lama argumen itu bisa diteruskan diam-diam ke Plotly sehingga grafik tidak tampil -> pakai use_container_width.
_NEW_WIDTH = _ver() >= (1, 50)


def stretch_call(fn, *args, **kwargs):
    """Lebarkan elemen penuh lintas-versi Streamlit."""
    if _NEW_WIDTH:
        try:
            return fn(*args, width="stretch", **kwargs)
        except (TypeError, StreamlitAPIException):
            pass
    return fn(*args, use_container_width=True, **kwargs)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return ("﻿" + df.to_csv(index=False)).encode("utf-8")  # BOM seperti ekspor asli


def to_excel_bytes(df: pd.DataFrame, sheet: str = "Data") -> bytes:
    buf = BytesIO()
    df.to_excel(buf, index=False, sheet_name=sheet[:31], engine="openpyxl")
    return buf.getvalue()


def to_json_bytes(obj) -> bytes:
    return json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
