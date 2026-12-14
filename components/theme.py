"""Tema, CSS, dan komponen HTML kecil (header, KPI, stat, callout, badge, flow, kartu)."""
from __future__ import annotations

import html as _html
import re
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

from components.icons import icon

ROOT = Path(__file__).resolve().parents[1]

# Palet: deep blue + putih + sentuhan pink
C = dict(lime="#B4F000", limeink="#3F7D00", primary="#2342C4", navy="#0B1F5B", sky="#5B8DEF", mint="#14B8A6", amber="#F59E0B", rose="#8FD400",
         violet="#6D5BD0", teal="#14B8A6", blue="#3B63E0", orange="#FB923C", pink="#B4F000",
         pos="#2342C4", neg="#B4F000", train="#4F73E8", test="#B4F000")
PALETTE = [C["primary"], C["pink"], C["sky"], C["navy"], C["violet"], C["teal"], C["amber"], C["blue"], C["rose"]]

_LIGHT = dict(bg="244 247 255", surface="255 255 255", soft="238 242 255", ink="11 31 91", muted="82 96 135", line="223 229 247")
_DARK = dict(bg="9 14 38", surface="19 28 66", soft="28 40 90", ink="232 237 255", muted="157 170 214", line="42 56 112")
_TONE = dict(primary="35,66,196", sky="91,141,239", mint="20,184,166", amber="245,158,11", rose="164,224,0",
             violet="109,91,208", gray="100,116,139", pink="198,255,61", navy="11,31,91")
_GRAD = dict(primary=("#1B33A8", "#4F73E8"), sky=("#3B63E0", "#8DB4FF"), mint=("#0E9F8E", "#5EEAD4"), amber=("#F59E0B", "#FCD34D"),
             rose=("#6FB300", "#D9FF70"), violet=("#5B45C2", "#A394F0"), gray=("#475569", "#94A3B8"), pink=("#8FD400", "#E8FFA6"),
             navy=("#0B1F5B", "#2F4FD0"))


_HDR_ICON = {"Overview": "home", "Dry Eye Disease Analysis": "home", "Dataset Explorer": "table", "Profiling": "search",
             "Visualization": "chart", "Preprocessing": "flask", "SMOTE": "scale", "Training": "cpu", "Cross Validation": "repeat",
             "Evaluation": "target", "Decision Stump": "tree", "Feature Importance": "trophy", "Prediction": "pulse", "About": "info"}


def theme_type() -> str:
    try:
        t = st.context.theme.type  # Streamlit >= 1.46
        return "dark" if t == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> dict:
    d = theme_type() == "dark"
    return dict(ink="#E8EDFF" if d else "#0B1F5B", muted="#9DAAD6" if d else "#526087",
                grid="#2A3870" if d else "#E3E8F8", dark=d)


def inject_css() -> None:
    t = _DARK if theme_type() == "dark" else _LIGHT
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    css = (ROOT / "assets" / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{root}{css}</style>", unsafe_allow_html=True)


def html(s: str) -> None:
    """Render HTML satu baris (tanpa baris kosong/indentasi agar tidak diparse sebagai markdown)."""
    st.markdown(re.sub(r"\n\s*", "", s), unsafe_allow_html=True)


def esc(x) -> str:
    return _html.escape(str(x))


def badge(text, tone: str = "primary", dot: bool = False) -> str:
    rgb = _TONE.get(tone, _TONE["primary"])
    return (f'<span class="dy-badge{" dot" if dot else ""}" style="background:rgba({rgb},.12);color:rgb({rgb})">'
            f"{esc(text)}</span>")


def chip(name: str, tone: str = "primary", size: int = 22, box: int = 46) -> str:
    g1, g2 = _GRAD.get(tone, _GRAD["primary"])
    return (f'<span class="dy-ico" style="width:{box}px;height:{box}px;background:linear-gradient(135deg,{g1},{g2})">'
            f'{icon(name, size, "#fff")}</span>')


def page_header(title: str, subtitle: str = "", badges: list[str] | None = None, icon_name: str | None = None) -> None:
    b = f'<div class="bd">{"".join(badges)}</div>' if badges else ""
    icon_name = icon_name or next((v for k, v in _HDR_ICON.items() if k.lower() in title.lower()), "eye")
    ic = f'<div class="hi">{icon(icon_name, 28, "#fff")}</div>'
    html(f'<div class="dy-header">{ic}<div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p>{b}</div></div>')


def kpi_card(label, value, hint="", tone="primary", icon="info") -> str:
    return (f'<div class="dy-kpi">{chip(icon, tone)}<div>'
            f'<div class="lb">{esc(label)}</div><div class="vl">{esc(value)}</div><div class="ht">{esc(hint)}</div></div></div>')


def kpi_row(items: list[dict], per_row: int = 4) -> None:
    for i in range(0, len(items), per_row):
        chunk = items[i:i + per_row]
        for col, it in zip(st.columns(per_row), chunk):
            with col:
                html(kpi_card(**it))


_LIME_TEXT = "#3F7D00"   # hijau stabilo versi tua agar terbaca di atas putih


def stat(label, value, sub=None, color=None) -> str:
    if color in (C["rose"], C["pink"], C["neg"]):
        color = _LIME_TEXT
    c = f' style="color:{color}"' if color else ""
    s = f'<div class="sb">{esc(sub)}</div>' if sub else ""
    return f'<div class="dy-stat"><div class="lb">{esc(label)}</div><div class="vl"{c}>{esc(value)}</div>{s}</div>'


def stat_row(items: list[tuple], ncols: int | None = None) -> None:
    """items: (label, value[, sub[, color]])."""
    ncols = ncols or len(items)
    for i in range(0, len(items), ncols):
        for col, it in zip(st.columns(ncols), items[i:i + ncols]):
            with col:
                html(stat(*it))


def callout(tone: str, title: str, body: str, icon_name: str | None = None) -> None:
    rgb = _TONE[tone]
    ic = f'<span style="display:inline-flex;vertical-align:-4px;margin-right:.45rem;color:rgb({rgb})">{icon(icon_name, 18, f"rgb({rgb})", 2)}</span>' if icon_name else ""
    html(f'<div class="dy-callout" style="border-color:rgba({rgb},.4);background:rgba({rgb},.08)">'
         f'<b class="t">{ic}{esc(title)}</b><div class="bd">{body}</div></div>')


def kv_list(pairs) -> None:
    html("".join(f'<div class="dy-kv"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in pairs))


def mapping(m: list[dict]) -> None:
    html("".join(f'<div class="dy-map"><em>{esc(x["source"])}</em>&rarr;<em class="t">'
                 f'{"+" if x["target"] > 0 and x["target"] != 0 else ""}{x["target"]}</em></div>' for x in m))


def flow_strip(steps: list[dict]) -> None:
    """steps: label, sub, icon (nama ikon SVG), tone."""
    parts = []
    for i, s_ in enumerate(steps):
        sub = f'<span>{esc(s_["sub"])}</span>' if s_.get("sub") else ""
        parts.append(f'<div class="st">{chip(s_["icon"], s_.get("tone", "primary"), 22, 44)}<b>{esc(s_["label"])}</b>{sub}</div>')
        if i < len(steps) - 1:
            parts.append(f'<div class="ar">{icon("arrow_right", 18, "#8FD400", 2.2)}</div>')
    html(f'<div class="dy-flow">{"".join(parts)}</div>')


@contextmanager
def card(title: str | None = None, subtitle: str | None = None):
    """Kartu bergaris (padanan ChartCard/Card)."""
    with st.container(border=True):
        if title:
            html(f'<p class="dy-ct">{esc(title)}</p>' + (f'<p class="dy-cs">{esc(subtitle)}</p>' if subtitle else '<p class="dy-cs"></p>'))
        yield


def section_title(title: str, subtitle: str | None = None) -> None:
    html(f'<p class="dy-ct">{esc(title)}</p>' + (f'<p class="dy-cs">{esc(subtitle)}</p>' if subtitle else ""))


def section_icon(name: str, title: str, subtitle: str | None = None, tone: str = "primary") -> None:
    sub = f'<p class="dy-cs">{esc(subtitle)}</p>' if subtitle else ""
    html(f'<div class="dy-sec">{chip(name, tone, 16, 32)}<div><p class="dy-ct">{esc(title)}</p>{sub}</div></div>')


def seg(label: str, options: dict, key: str, index: int = 0):
    """Kontrol segmented (padanan komponen Segmented). options: {id: label}. Mengembalikan id."""
    ids = list(options)
    return st.radio(label, ids, index=index, format_func=lambda k: options[k], horizontal=True, key=key,
                    label_visibility="collapsed")
