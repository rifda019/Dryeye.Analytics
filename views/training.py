import pandas as pd
import streamlit as st

from components.charts import lines, show
from components.tables import data_grid
from components.theme import C, badge, card, esc, flow_strip, html, page_header, section_title, seg, stat_row
from utils.data_loader import load_analytics

d = load_analytics()
m = d["model"]
rounds = d["rounds"]
FC = [C["primary"], C["sky"], C["mint"], C["amber"], C["rose"]]
page_header("AdaBoost Model Training", "Decision Stump as Weak Learner", [badge(f"scikit-learn {m['sklearn_version']}", "primary", True)])

cfg = [("Algorithm", f"{m['algorithm']} ({m['sklearn_algorithm']})"), ("Weak Learner", "Decision Tree"), ("Maximum Depth", m["max_depth"]),
       ("Number of Estimators", m["n_estimators"]), ("Learning Rate", m["learning_rate"]), ("Random State", m["random_state"]),
       ("Cross Validation", "5-Fold (Stratified)"), ("Balancing", f"SMOTE (k={d['smote']['params']['k_neighbors']})")]
for i in range(0, 8, 4):
    for j, (col, (k, v)) in enumerate(zip(st.columns(4), cfg[i:i + 4])):
        with col:
            html(f'<div class="dy-stat"><div class="lb">{esc(k)}</div><div class="vl" style="color:{FC[(i + j) % 5]}">{esc(v)}</div></div>')
st.caption("scikit-learn ≥ 1.6 hanya menyediakan algoritma SAMME (parameter algorithm sudah dihapus), sehingga SAMME adalah algoritma yang digunakan. "
           "Konfigurasi model tidak diubah dari definisi pipeline.")

flow_strip([
    dict(label="Dataset", sub=f"{d['meta']['total_rows']:,} baris", icon="database", tone="sky"),
    dict(label="Training Data", sub="4 dari 5 fold + SMOTE", icon="scissors", tone="primary"),
    dict(label="Decision Stump", sub="max_depth = 1", icon="tree", tone="rose"),
    dict(label="AdaBoost Weighting", sub="ε → α = ln((1−ε)/ε)", icon="scale", tone="amber"),
    dict(label="Iteration", sub=f"{m['n_estimators']} ronde", icon="refresh", tone="violet"),
    dict(label="Final Prediction", sub="voting berbobot sign(Σαh)", icon="flag", tone="mint"),
])

st.markdown("**Fold:**")
fold = int(seg("Fold", {str(f): f"Fold {f}" for f in range(1, 6)}, "tr_fold"))
one = [r for r in rounds if r["fold"] == fold]
stat_row([("Error terkecil (ε)", f"{min(r['error'] for r in one):.4f}", None, C["mint"]),
          ("Error terbesar (ε)", f"{max(r['error'] for r in one):.4f}", None, C["rose"]),
          ("Σ α (bobot total)", f"{sum(r['alpha'] for r in one):.3f}", None, C["primary"])])

c1, c2 = st.columns(2)
with c1, card(f"Weighted Error (ε) per ronde — Fold {fold}", "Gunakan slider di bawah grafik untuk zoom"):
    show(lines(one, "round", [dict(key="error", name="Weighted error ε", color=C["rose"])], area=True, height=320, brush=True), "tr_err")
with c2, card(f"Model Weight (α) per ronde — Fold {fold}", "α = ln((1−ε)/ε) (SAMME, 2 kelas)"):
    show(lines(one, "round", [dict(key="alpha", name="Alpha α", color=C["primary"])], area=True, height=320, brush=True), "tr_alpha")

by_round = []
for i in range(m["n_estimators"]):
    o = {"round": i + 1}
    for r in rounds:
        if r["round"] == i + 1:
            o[f"e{r['fold']}"] = r["error"]
            o[f"a{r['fold']}"] = r["alpha"]
    by_round.append(o)
c1, c2 = st.columns(2)
with c1, card("Perbandingan Weighted Error antar fold", "Lima fold pada setiap ronde"):
    show(lines(by_round, "round", [dict(key=f"e{f}", name=f"Fold {f}", color=FC[f - 1]) for f in range(1, 6)], height=320, brush=True), "tr_cmp_e")
with c2, card("Perbandingan Model Weight antar fold"):
    show(lines(by_round, "round", [dict(key=f"a{f}", name=f"Fold {f}", color=FC[f - 1]) for f in range(1, 6)], height=320, brush=True), "tr_cmp_a")

st.markdown(f"#### Detail ronde awal — Fold {fold}")
for r in one[:3]:
    with st.expander(f"Round {r['round']} — Weak learner: Decision Stump pada \"{r['feature']}\" · Trained", expanded=(r["round"] == 1)):
        stat_row([("Weighted Error (ε)", f"{r['error']:.6f}", None, C["rose"]), ("Model Weight (α)", f"{r['alpha']:.6f}", None, C["primary"]),
                  ("Weak Learner", "Stump", r["feature"]), ("Status", "Trained")])
st.caption(f"Dan seterusnya hingga ronde {m['n_estimators']} — lihat tabel lengkap di bawah.")

with card():
    section_title("Tabel Ronde AdaBoost", f"Fold · Round · Weighted Error · Model Weight — {len(rounds)} baris (5 fold × {m['n_estimators']} ronde)")
    df = pd.DataFrame([{"Fold": r["fold"], "Round": r["round"], "Weighted Error (ε)": r["error"], "Model Weight (α)": r["alpha"],
                        "Weak Learner": f"Stump · {r['feature']}", "Status": "Trained"} for r in rounds])
    data_grid(df, "tr_tbl", "adaboost_rounds", page_sizes=(10, 25, 50, 250), column_filters=True,
              display={"Weighted Error (ε)": lambda v: f"{v:.6f}", "Model Weight (α)": lambda v: f"{v:.6f}"})
