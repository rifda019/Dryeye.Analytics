import pandas as pd
import streamlit as st

from components.charts import bars, show
from components.tables import data_grid
from components.theme import C, badge, callout, card, esc, html, kpi_row, page_header, section_title, stat_row
from utils.data_loader import load_analytics
from utils.formatting import n, pct

d = load_analytics()
f, s = d["cv"]["folds"], d["cv"]["summary"]
page_header("Cross Validation", "Stratified 5-Fold Cross Validation · AdaBoost + Decision Stump + SMOTE (hanya pada data training)")

with card("Pembagian Dataset per Fold", "Setiap fold bergantian menjadi data testing; sisanya menjadi data training (SMOTE diterapkan hanya pada data training)"):
    html(badge("Training", "sky", True) + badge("Testing", "violet", True))
    rows = []
    for x in f:
        segs = "".join(f'<div style="background:{C["test"] if sg == x["fold"] else C["train"]}" title="{"Testing · " + n(x["test_count"]) + " sampel" if sg == x["fold"] else "Training"}">'
                       f'{"Test" if sg == x["fold"] else "Train"}</div>' for sg in range(1, 6))
        rows.append(f'<div class="dy-fold"><b>Fold {x["fold"]}</b><div class="seg">{segs}</div>'
                    f'<span class="nt"><b>{n(x["train_count"])}</b> train · <b>{n(x["test_count"])}</b> test</span></div>')
    html("".join(rows))
    st.caption("Ilustrasi 5 partisi sama besar. Pembagian sebenarnya memakai StratifiedKFold(shuffle=True, random_state=42) sehingga proporsi kelas Y/N tiap fold terjaga; "
               "kolom cv_test_fold pada Dataset Explorer menunjukkan fold tiap baris.")

kpi_row([
    dict(label="Average 5-Fold Accuracy", value=f"{s['mean_accuracy'] * 100:.2f}%", hint=f"± {s['std_accuracy'] * 100:.2f} std", tone="primary", icon="target"),
    dict(label=f"Best Fold (Fold {s['best_fold']})", value=f"{s['max_accuracy'] * 100:.2f}%", tone="mint", icon="award"),
    dict(label=f"Worst Fold (Fold {s['worst_fold']})", value=f"{s['min_accuracy'] * 100:.2f}%", tone="rose", icon="trend_down"),
    dict(label="Fold Consistency", value=f"{s['consistency'] * 100:.2f}%", hint="1 − (max − min)", tone="amber", icon="trend_up"),
])

chart = [dict(fold=f"Fold {x['fold']}", acc=round(x["test_accuracy"] * 100, 2), tr=round(x["train_accuracy"] * 100, 2)) for x in f]
c1, c2 = st.columns([2, 1])
with c1, card("Accuracy per Fold", "Testing accuracy (%) dengan garis rata-rata"):
    show(bars(chart, "fold", [dict(key="acc", name="Testing accuracy", color=C["primary"]), dict(key="tr", name="Training accuracy", color=C["sky"])],
              y_domain=(40, 80), tick_suffix="%", labels=True, label_fmt=lambda v: f"{v}%", height=330), "cv_acc")
with c2, card():
    section_title("Statistik Accuracy")
    stat_row([("Average", pct(s["mean_accuracy"]), None, C["primary"])])
    stat_row([("Min", pct(s["min_accuracy"]), None, C["rose"]), ("Max", pct(s["max_accuracy"]), None, C["mint"])])
    stat_row([("Rata-rata training accuracy", pct(s["mean_train_accuracy"]), None, C["sky"])])

with card():
    section_title("Fold Performance", "Training accuracy dihitung pada data training asli (tanpa sampel sintetis).")
    df = pd.DataFrame([{"Fold": f"Fold {x['fold']}", "Training Data": x["train_count"], "Testing Data": x["test_count"],
                        "Training Accuracy": x["train_accuracy"], "Testing Accuracy": x["test_accuracy"]} for x in f])
    data_grid(df, "cv_tbl", "fold_performance", page_sizes=(5,), default_page_size=5,
              display={"Training Data": n, "Testing Data": n, "Training Accuracy": pct, "Testing Accuracy": pct})
callout("amber", "Interpretasi",
        f"Rata-rata akurasi {pct(s['mean_accuracy'])} lebih rendah daripada baseline \"selalu tebak Y\" ({pct(s['baseline_majority'])}). Karena SMOTE menyeimbangkan "
        "training, model tidak lagi condong ke Y sehingga akurasi turun, tetapi specificity naik. Angka di atas adalah hasil nyata dari data ini, bukan simulasi.")
