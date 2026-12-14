"""Padanan Python untuk src/lib/format.ts (format angka/persen/p-value) dan helper tampilan."""
from __future__ import annotations

import math
from typing import Any


def fmt(v: Any, d: int = 2) -> str:
    """toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: 0})."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    s = f"{v:,.{d}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def n(v: Any) -> str:
    """Bilangan bulat dengan pemisah ribuan (padanan toLocaleString())."""
    return f"{int(round(v)):,}"


def pct(v: float, d: int = 2) -> str:
    return f"{v * 100:.{d}f}%"


def pct_raw(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}%"


def p_fmt(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def js_str(v: Any) -> str:
    """Representasi teks seperti String(v) di JavaScript (dipakai untuk pencarian/filter tabel)."""
    if v is None:
        return ""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v)


def to_fixed(v: Any, d: int = 4) -> str:
    """Angka non-integer -> toFixed(d); lainnya -> String(v) (perilaku PreviewTable asli)."""
    if isinstance(v, float) and not v.is_integer():
        return f"{v:.{d}f}"
    return js_str(v)
