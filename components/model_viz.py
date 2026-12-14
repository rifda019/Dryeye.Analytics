"""Visualisasi model: Confusion Matrix (HTML) dan Decision Stump (SVG)."""
from __future__ import annotations

import streamlit as st

from components.theme import C, html, esc


def confusion_matrix(TP: int, TN: int, FP: int, FN: int) -> None:
    total = TP + TN + FP + FN
    mx = max(TP, TN, FP, FN) or 1

    def cell(k, v, label, ok):
        a = 0.15 + 0.75 * (v / mx)
        rgb = "37,99,235" if ok else "244,63,94"
        return (f'<div class="c" style="background:rgba({rgb},{a:.3f})"><small>{k} · {label}</small>'
                f'<strong>{v:,}</strong><span>{v / total * 100:.1f}%</span></div>')

    html('<div class="dy-cm">'
         '<div></div><div class="h">Predicted<br>Positive (+1)</div><div class="h">Predicted<br>Negative (−1)</div>'
         '<div class="h" style="align-self:center;text-align:right">ACTUAL<br>Positive (+1)</div>' + cell("TP", TP, "True Positive", True) + cell("FN", FN, "False Negative", False) +
         '<div class="h" style="align-self:center;text-align:right">ACTUAL<br>Negative (−1)</div>' + cell("FP", FP, "False Positive", False) + cell("TN", TN, "True Negative", True) +
         '</div>')
    st.caption("Biru = prediksi benar · Merah muda = prediksi salah (warna lebih pekat = jumlah lebih besar). "
               "TP: Dry Eye diprediksi Dry Eye · FN: Dry Eye diprediksi No Dry Eye · FP: No Dry Eye diprediksi Dry Eye · "
               "TN: No Dry Eye diprediksi No Dry Eye.")


def _node(x, y, kind, title, n, color, info=None, w=250, h=116):
    pos = n["predicted"] == 1
    s = (f'<rect x="{x - w / 2}" y="{y}" width="{w}" height="{h}" rx="20" fill="#FFFFFF" stroke="{color}" stroke-width="2.5"/>'
         f'<rect x="{x - w / 2}" y="{y}" width="{w}" height="30" rx="20" fill="{color}" fill-opacity="0.14"/>'
         f'<rect x="{x - w / 2}" y="{y + 20}" width="{w}" height="10" fill="{color}" fill-opacity="0.14"/>'
         f'<text x="{x}" y="{y + 20}" text-anchor="middle" font-size="12" font-weight="800" fill="{color}">{"ROOT NODE" if kind == "root" else "LEAF NODE"}</text>'
         f'<text x="{x}" y="{y + 50}" text-anchor="middle" font-size="14" font-weight="800" fill="#0F172A">{esc(title)}</text>'
         f'<text x="{x}" y="{y + 71}" text-anchor="middle" font-size="12" fill="#5B6B82">samples = {n["samples"]:,} · gini = {n["gini"]:.4f}</text>'
         f'<text x="{x}" y="{y + 89}" text-anchor="middle" font-size="12" fill="#5B6B82">value = [{n["value"][0]:.3f}, {n["value"][1]:.3f}]</text>')
    if kind == "leaf":
        col = "#3F7D00" if pos else "#059669"
        s += (f'<rect x="{x - 82}" y="{y + h + 8}" width="164" height="30" rx="15" fill="{C["rose"] if pos else C["mint"]}" fill-opacity="0.2"/>'
              f'<text x="{x}" y="{y + h + 28}" text-anchor="middle" font-size="13" font-weight="800" fill="{col}">Class {"+1 · Dry Eye" if pos else "−1 · No Dry Eye"}</text>')
    elif info:
        s += f'<text x="{x}" y="{y + 107}" text-anchor="middle" font-size="11" fill="#5B6B82">{esc(info)}</text>'
    return s


def decision_tree(s: dict) -> None:
    """Gambar decision stump (port DecisionTree.tsx) sebagai SVG via st.image."""
    W, H = 760, 400
    binary = s["is_binary"]
    thr = "0.5 (0 = N/F, 1 = Y/M)" if binary else f'{s["threshold_original"]:,.2f}'
    tv = "0.5" if binary else f'{s["threshold_original"]:.2f}'
    left = f'{s["feature"]} ≤ 0.5 (= 0)' if binary else f'{s["feature"]} ≤ {tv}'
    right = f'{s["feature"]} > 0.5 (= 1)' if binary else f'{s["feature"]} > {tv}'
    rx0, lx, rx = W / 2, 190, W - 190
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, Helvetica, sans-serif">',
           '<rect width="100%" height="100%" fill="#FFFFFF" rx="16"/>',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5B6B82"/></marker></defs>',
           _node(rx0, 6, "root", f'{s["feature"]} ≤ {tv} ?', s["root"], C["primary"], f'threshold (skala model) = {s["threshold_scaled"]}')]
    for i, (bx, lab, sub, nd) in enumerate([(lx, "True · ≤", left, s["left"]), (rx, "False · >", right, s["right"])]):
        off = 40 if i else -40
        mid = (rx0 + bx) / 2 - (-20 if i else 20)
        out.append(f'<path d="M{rx0 + off} 122 C {rx0 + off} 190, {bx} 170, {bx} 232" fill="none" stroke="#5B6B82" stroke-width="2.2" marker-end="url(#arrow)"/>')
        out.append(f'<rect x="{mid - 54}" y="150" width="108" height="24" rx="12" fill="#FFFFFF" stroke="#E2EAF5"/>'
                   f'<text x="{mid}" y="166" text-anchor="middle" font-size="11" font-weight="800" fill="#0F172A">{lab}</text>')
        out.append(_node(bx, 236, "leaf", sub, nd, C["rose"] if nd["predicted"] == 1 else C["mint"]))
    out.append(f'<text x="{W / 2}" y="{H - 4}" text-anchor="middle" font-size="11" fill="#5B6B82">Threshold: {esc(thr)}</text></svg>')
    svg = "".join(out)
    import base64
    b64 = base64.b64encode(svg.encode("utf-8")).decode()
    st.markdown(f'<div style="text-align:center"><img alt="Decision stump" src="data:image/svg+xml;base64,{b64}" style="max-width:100%;height:auto"/></div>',
                unsafe_allow_html=True)
