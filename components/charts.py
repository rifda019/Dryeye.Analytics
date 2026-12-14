"""Grafik Plotly (padanan Charts.tsx, Heatmap.tsx, BoxPlot.tsx)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components.helpers import stretch_call
from components.theme import C, tokens


def show(fig, key: str) -> None:
    """Tampilkan grafik; bila gagal, tampilkan pesan di tempat grafik (halaman tidak terhenti)."""
    if fig is None:
        st.info("Data grafik tidak tersedia.")
        return
    try:
        stretch_call(st.plotly_chart, fig, key=key, config={"displaylogo": False, "responsive": True})
    except Exception as e:  # noqa: BLE001
        st.warning(f"Grafik '{key}' tidak dapat ditampilkan: {type(e).__name__}: {e}")


def _base(fig: go.Figure, height: int, legend: bool = True, **kw) -> go.Figure:
    t = tokens()
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=t["muted"], size=12), showlegend=legend,
                      legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
                      hoverlabel=dict(font_size=12), **kw)
    fig.update_xaxes(gridcolor=t["grid"], linecolor=t["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=t["grid"], linecolor=t["grid"], zeroline=False)
    return fig


def bars(data: list[dict], x: str, series: list[dict], *, horizontal=False, stacked=False, labels=False,
         height=300, y_domain=None, tick_suffix="", tick_fmt=None, color_by_point=None, x_angle=False,
         legend=None, label_fmt=None):
    """series: [{key, name, color}]. data: list of dict."""
    fig = go.Figure()
    cats = [d[x] for d in data]
    for s in series:
        vals = [d[s["key"]] for d in data]
        marker = dict(color=color_by_point if color_by_point else s["color"])
        tr = go.Bar(name=s["name"], marker=marker,
                    hovertemplate="<b>%{" + ("y" if horizontal else "x") + "}</b><br>" + s["name"] + ": %{" +
                                  ("x" if horizontal else "y") + (":" + tick_fmt if tick_fmt else ":,") + "}" + tick_suffix + "<extra></extra>")
        if horizontal:
            tr.update(x=vals, y=cats, orientation="h")
        else:
            tr.update(x=cats, y=vals)
        if labels:
            tr.update(text=[label_fmt(v) if label_fmt else (f"{v:,}" if isinstance(v, int) else f"{v:,.2f}".rstrip("0").rstrip("."))
                            for v in vals], textposition="inside" if stacked else "outside", cliponaxis=False)
        fig.add_trace(tr)
    show_legend = legend if legend is not None else len(series) > 1
    _base(fig, height, show_legend, barmode="stack" if stacked else "group", bargap=0.25)
    if horizontal:
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_xaxes(ticksuffix=tick_suffix, **({"range": list(y_domain)} if y_domain else {}),
                         **({"tickformat": tick_fmt} if tick_fmt else {}))
    else:
        fig.update_yaxes(ticksuffix=tick_suffix, **({"range": list(y_domain)} if y_domain else {}),
                         **({"tickformat": tick_fmt} if tick_fmt else {}))
        if x_angle:
            fig.update_xaxes(tickangle=-40)
    return fig


def donut(data: list[dict], center_value="", center_label="", height=260):
    """data: [{name, value, color}]."""
    t = tokens()
    fig = go.Figure(go.Pie(labels=[d["name"] for d in data], values=[d["value"] for d in data], hole=0.66,
                           marker=dict(colors=[d["color"] for d in data], line=dict(color="rgba(0,0,0,0)", width=0)),
                           sort=False, textinfo="percent", direction="clockwise",
                           hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
    _base(fig, height, True)
    fig.update_layout(annotations=[dict(text=f"<span style='font-size:22px;color:{t['ink']}'><b>{center_value}</b></span><br>{center_label}",
                                        x=0.5, y=0.5, showarrow=False, font=dict(size=12, color=t["muted"]))])
    return fig


def lines(data: list[dict], x: str, series: list[dict], *, height=280, area=False, y_domain=None, tick_suffix="",
          brush=False):
    fig = go.Figure()
    for s in series:
        fig.add_trace(go.Scatter(x=[d[x] for d in data], y=[d[s["key"]] for d in data], name=s["name"], mode="lines+markers" if len(data) <= 12 else "lines",
                                 line=dict(color=s["color"], width=2.5, shape="spline" if len(data) <= 12 else "linear"),
                                 fill="tozeroy" if area else None,
                                 fillcolor=_alpha(s["color"], .12) if area else None,
                                 hovertemplate="%{x}: %{y:,.4~f}" + tick_suffix + "<extra>" + s["name"] + "</extra>"))
    _base(fig, height, len(series) > 1)
    fig.update_yaxes(ticksuffix=tick_suffix, **({"range": list(y_domain)} if y_domain else {}))
    if brush:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
    return fig


def _alpha(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def histogram(bins: list[dict], kde: list[dict] | None = None, show_kde=False, split_target=False, height=260,
              color=None):
    """Histogram (+ KDE diskalakan ke jumlah per bin seperti HistogramChart asli)."""
    color = color or C["primary"]
    total = sum(b["count"] for b in bins)
    w = (bins[0]["x1"] - bins[0]["x0"]) if bins else 1
    mids = [b.get("mid", (b["x0"] + b["x1"]) / 2) for b in bins]
    fig = go.Figure()
    if split_target:
        fig.add_bar(x=mids, y=[b["y"] for b in bins], width=w * 0.96, name="Dry Eye (Y)", marker_color=C["pos"])
        fig.add_bar(x=mids, y=[b["n"] for b in bins], width=w * 0.96, name="No Dry Eye (N)", marker_color=C["neg"])
        fig.update_layout(barmode="stack")
    else:
        fig.add_bar(x=mids, y=[b["count"] for b in bins], width=w * 0.96, name="Frekuensi", marker_color=color, opacity=.88)
    if show_kde and kde:
        fig.add_trace(go.Scatter(x=[p["x"] for p in kde], y=[p["y"] * total * w for p in kde], name="KDE", mode="lines",
                                 line=dict(color=C["rose"], width=2.5, shape="spline")))
    _base(fig, height, split_target or (show_kde and bool(kde)))
    return fig


def heatmap(labels: list[str], matrix: list[list[float]], height=720):
    scale = [[0, C["pink"]], [0.46, "#F8FAFF"], [0.54, "#F8FAFF"], [1, C["primary"]]]
    fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, zmin=-1, zmax=1, colorscale=scale,
                               hovertemplate="%{y} × %{x}: %{z:.4f}<extra></extra>",
                               colorbar=dict(title="r", thickness=12)))
    _base(fig, height, False)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(tickangle=-60, automargin=True)
    return fig


def boxplot(boxes: list[dict], domain: tuple[float, float], height=None):
    """boxes: [{label, box: {min,whisker_low,q1,median,q3,whisker_high,max}, color}] - horizontal."""
    fig = go.Figure()
    for b in boxes:
        bx = b["box"]
        fig.add_trace(go.Box(y=[b["label"]], orientation="h", name=b["label"], q1=[bx["q1"]], median=[bx["median"]],
                             q3=[bx["q3"]], lowerfence=[bx["whisker_low"]], upperfence=[bx["whisker_high"]],
                             fillcolor=_alpha(b["color"], .22), line=dict(color=b["color"], width=2),
                             hovertemplate=f"min {bx['min']} · Q1 {bx['q1']} · median {bx['median']} · Q3 {bx['q3']} · "
                                           f"max {bx['max']}<br>whisker [{bx['whisker_low']}, {bx['whisker_high']}]<extra>{b['label']}</extra>"))
        outl = [v for v in (bx["min"] if bx["min"] < bx["whisker_low"] else None,
                            bx["max"] if bx["max"] > bx["whisker_high"] else None) if v is not None]
        if outl:
            fig.add_trace(go.Scatter(x=outl, y=[b["label"]] * len(outl), mode="markers", showlegend=False,
                                     marker=dict(symbol="circle-open", size=9, color=C["rose"], line=dict(width=2))))
    _base(fig, height or (len(boxes) * 70 + 60), False)
    fig.update_xaxes(range=list(domain))
    return fig
