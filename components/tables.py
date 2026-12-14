"""DataGrid Streamlit: pencarian global, filter kolom (>10, <=5, 20-40, teks), pilih kolom, sorting,
pagination, pemilihan baris, dan ekspor CSV/Excel (padanan DataGrid.tsx)."""
from __future__ import annotations

import hashlib
import re
from typing import Callable

import pandas as pd
import streamlit as st

from components.helpers import stretch_call, to_csv_bytes, to_excel_bytes
from utils.formatting import js_str

_OP = re.compile(r"^(>=|<=|>|<|=)\s*(-?\d+(\.\d+)?)$")
_RANGE = re.compile(r"^(-?\d+(\.\d+)?)\s*-\s*(-?\d+(\.\d+)?)$")


def _as_text(s: pd.Series) -> pd.Series:
    if pd.api.types.is_float_dtype(s):
        return s.map(js_str)
    return s.astype(str)


def match_filter(s: pd.Series, q: str) -> pd.Series:
    """Port matchFilter (DataGrid.tsx): operator/rentang untuk kolom numerik, selain itu substring."""
    q = q.strip()
    if not q:
        return pd.Series(True, index=s.index)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        m = _OP.match(q)
        if m:
            v = float(m.group(2))
            return {">": s > v, "<": s < v, ">=": s >= v, "<=": s <= v, "=": s == v}[m.group(1)]
        m = _RANGE.match(q)
        if m:
            return (s >= float(m.group(1))) & (s <= float(m.group(3)))
    return _as_text(s).str.lower().str.contains(q.lower(), regex=False)


def data_grid(df: pd.DataFrame, key: str, filename: str = "data", *, page_sizes=(10, 25, 50, 100),
              default_page_size: int = 10, column_filters: bool = False, selectable: bool = False,
              hidden: tuple = (), initial_sort: tuple | None = None, height: int | None = None,
              display: dict[str, Callable] | None = None, sheet: str = "Data",
              search_placeholder: str = "Cari di semua kolom…", numeric_right: bool = True) -> pd.DataFrame:
    """Tampilkan tabel interaktif. Mengembalikan baris terpilih (DataFrame, nilai asli) bila selectable.
    display: {kolom: fungsi(nilai)->str} hanya untuk tampilan (pengurutan/filter/ekspor memakai nilai asli)."""
    display = display or {}
    all_cols = list(df.columns)
    c1, c2, c3, c4 = st.columns([3, 2, 1.3, 1.2])
    search = c1.text_input("Cari", key=f"{key}_q", placeholder=search_placeholder, label_visibility="collapsed")
    sort_opts = ["(tanpa urutan)"] + all_cols
    sidx = sort_opts.index(initial_sort[0]) if initial_sort and initial_sort[0] in sort_opts else 0
    sort_col = c2.selectbox("Urutkan", sort_opts, index=sidx, key=f"{key}_sort", label_visibility="collapsed",
                            help="Urutkan berdasarkan kolom")
    dir_opts = ["Naik", "Turun"]
    sdir = c3.selectbox("Arah", dir_opts, index=1 if (initial_sort and initial_sort[1]) else 0, key=f"{key}_dir",
                        label_visibility="collapsed")
    sizes = list(page_sizes)
    dps = default_page_size if default_page_size in sizes else sizes[0]
    psize = c4.selectbox("Baris/hal", sizes, index=sizes.index(dps), key=f"{key}_ps", label_visibility="collapsed",
                         help="Jumlah baris per halaman")

    with st.expander("Kolom & filter", expanded=False):
        default_cols = [c for c in all_cols if c not in hidden]
        vis = st.multiselect("Kolom yang ditampilkan", all_cols, default=default_cols, key=f"{key}_cols")
        filters: dict[str, str] = {}
        if column_filters:
            st.caption("Filter kolom: teks biasa, atau untuk kolom angka gunakan operator seperti >30, <=5, atau rentang 20-40.")
            per = 4
            for i in range(0, len(vis), per):
                for col, name in zip(st.columns(per), vis[i:i + per]):
                    v = col.text_input(name, key=f"{key}_f_{name}", placeholder=">10, 5-20" if pd.api.types.is_numeric_dtype(df[name]) else "filter…")
                    if v.strip():
                        filters[name] = v

    work = df
    if search.strip() and vis:
        q = search.strip().lower()
        mask = pd.Series(False, index=work.index)
        for c in vis:
            mask |= _as_text(work[c]).str.lower().str.contains(q, regex=False)
        work = work[mask]
    for name, q in filters.items():
        work = work[match_filter(work[name], q)]
    if sort_col != "(tanpa urutan)":
        work = work.sort_values(sort_col, ascending=(sdir == dir_opts[0]), kind="stable")

    total = len(work)
    pages = max(1, -(-total // psize))
    sig = hashlib.md5(repr((search, sorted(filters.items()), sort_col, sdir, psize, tuple(vis))).encode()).hexdigest()[:8]
    pc1, pc2 = st.columns([1, 3])
    page = pc1.number_input("Halaman", min_value=1, max_value=pages, value=1, step=1, key=f"{key}_pg_{sig}")
    start = (page - 1) * psize
    end = min(start + psize, total)
    pc2.caption(f"Menampilkan {start + 1 if total else 0:,}–{end:,} dari {total:,} baris · halaman {page}/{pages}"
                f"{'' if total == len(df) else f' (difilter dari {len(df):,})'}")

    page_raw = work.iloc[start:end][vis] if vis else work.iloc[start:end]
    page_disp = page_raw.copy()
    for col, fn in display.items():
        if col in page_disp.columns:
            page_disp[col] = page_raw[col].map(fn)
    h = height or min(38 * (len(page_disp) + 1) + 6, 640)
    if total == 0 or not vis:
        st.info("Tidak ada hasil. Ubah kata kunci pencarian atau hapus filter kolom.")
        selected = page_raw.iloc[0:0]
    elif selectable:
        ev = stretch_call(st.dataframe, page_disp, hide_index=True, height=h, on_select="rerun",
                          selection_mode="multi-row", key=f"{key}_df_{sig}_{page}")
        idx = list(ev.selection.rows) if ev is not None else []
        selected = page_raw.iloc[idx]
    else:
        stretch_call(st.dataframe, page_disp, hide_index=True, height=h)
        selected = page_raw.iloc[0:0]

    exp = work[vis] if vis else work
    b1, b2, b3, _ = st.columns([1, 1, 1.4, 3])
    b1.download_button("CSV", to_csv_bytes(exp), icon=":material/download:", file_name=f"{filename}.csv", mime="text/csv", key=f"{key}_dl_csv")
    xkey = f"{key}_xlsx"
    if b2.button("Siapkan Excel", icon=":material/table_view:", key=f"{key}_xbtn", help="Membuat file Excel dari data yang sedang difilter"):
        with st.spinner("Menyiapkan file Excel…"):
            st.session_state[xkey] = (sig, to_excel_bytes(exp, sheet))
    cached = st.session_state.get(xkey)
    if cached and cached[0] == sig:
        b2.download_button("Unduh Excel", cached[1], icon=":material/download:", file_name=f"{filename}.xlsx", key=f"{key}_dl_xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if selectable:
        b3.download_button(f"Ekspor terpilih ({len(selected)})", to_csv_bytes(selected), icon=":material/download:", disabled=len(selected) == 0,
                           file_name=f"{filename}_selected.csv", mime="text/csv", key=f"{key}_dl_sel")
    return selected


def preview_table(rows, cols, title: str | None = None) -> None:
    """Tabel pratinjau kecil (padanan PreviewTable.tsx): angka non-integer ditampilkan 4 desimal."""
    if not rows:
        return
    from utils.formatting import to_fixed
    if title:
        st.markdown(f"**{title}**")
    df = pd.DataFrame([{c: to_fixed(r.get(c)) for c in cols} for r in rows])
    stretch_call(st.dataframe, df, hide_index=True)
