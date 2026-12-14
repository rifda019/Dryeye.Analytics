import pandas as pd
import streamlit as st

from components.charts import bars, donut, show
from components.model_viz import confusion_matrix
from components.tables import data_grid
from components.theme import C, callout, card, esc, html, page_header, section_icon, section_title, seg, stat_row
from utils.data_loader import load_analytics
from utils.formatting import n, pct

d = load_analytics()
e = d["evaluation"]
cm, p, f = e["confusion"], e["prediction"], d["cv"]["folds"]
page_header("Model Evaluation", "Hasil evaluasi klasifikasi dari prediksi out-of-fold: setiap sampel diprediksi oleh model yang tidak pernah melihatnya.")

scope = seg("Cakupan", {"all": "Gabungan 5 fold", **{str(x["fold"]): f"F{x['fold']}" for x in f}}, "ev_scope")
if scope == "all":
    use = cm
else:
    x = f[int(scope) - 1]
    use = dict(TP=x["tp"], TN=x["tn"], FP=x["fp"], FN=x["fn"])
TP, TN, FP, FN = use["TP"], use["TN"], use["FP"], use["FN"]
tot = TP + TN + FP + FN
pr = TP / (TP + FP) if TP + FP else 0
rc = TP / (TP + FN) if TP + FN else 0
mt = dict(accuracy=(TP + TN) / tot, precision=pr, recall=rc, f1=(2 * pr * rc) / (pr + rc) if pr + rc else 0,
          specificity=TN / (TN + FP) if TN + FP else 0, sensitivity=rc)

c1, c2 = st.columns([3, 2])
with c1, card("Confusion Matrix", f"Gabungan prediksi test seluruh fold · n = {n(tot)}" if scope == "all" else f"Fold {scope}"):
    confusion_matrix(TP, TN, FP, FN)
with c2, card():
    section_title("Komponen")
    stat_row([("True Positive (TP)", n(TP), None, C["primary"]), ("True Negative (TN)", n(TN), None, C["primary"])])
    stat_row([("False Positive (FP)", n(FP), None, C["rose"]), ("False Negative (FN)", n(FN), None, C["rose"])])
    st.caption("Positive = Dry Eye Disease (Y / +1) · Negative = No Dry Eye (N / −1). Specificity = TN/(TN+FP), Sensitivity = Recall = TP/(TP+FN).")

st.markdown("#### Performance Summary")
cards = [("Accuracy", mt["accuracy"], "#60A5FA"), ("Precision", mt["precision"], "#A78BFA"), ("Recall", mt["recall"], "#34D399"),
         ("F1 Score", mt["f1"], "#FB923C"), ("Specificity", mt["specificity"], "#2DD4BF"), ("Sensitivity", mt["sensitivity"], "#34D399")]
for col, (k, v, c) in zip(st.columns(6), cards):
    with col:
        html(f'<div class="dy-metric"><div class="bar" style="background:{c}"></div><div class="lb">{k}</div>'
             f'<div class="vl" style="color:{c}">{v * 100:.2f}%</div><div class="pb"><div style="width:{v * 100}%;background:{c}"></div></div></div>')

fm = [dict(fold=f"Fold {x['fold']}", Accuracy=round(x["test_accuracy"] * 100, 2), Precision=round(x["precision"] * 100, 2), Recall=round(x["recall"] * 100, 2),
           F1=round(x["f1"] * 100, 2), Specificity=round(x["specificity"] * 100, 2)) for x in f]
c1, c2 = st.columns(2)
with c1, card("Metrik per Fold", "Perbandingan metrik pada tiap fold (%)"):
    show(bars(fm, "fold", [dict(key=k, name=k, color=c) for k, c in (("Accuracy", "#60A5FA"), ("Precision", "#A78BFA"), ("Recall", "#34D399"), ("F1", "#FB923C"), ("Specificity", "#2DD4BF"))],
              height=320, y_domain=(0, 100), tick_suffix="%"), "ev_fold")
with c2, card("Actual vs Predicted", "Jumlah sampel per kelas (gabungan out-of-fold)"):
    show(bars([dict(name="Positive (+1)", Actual=p["actual_pos"], Predicted=p["pred_pos"]), dict(name="Negative (−1)", Actual=p["actual_neg"], Predicted=p["pred_neg"])],
              "name", [dict(key="Actual", name="Actual", color=C["primary"]), dict(key="Predicted", name="Predicted", color=C["sky"])], labels=True, height=320), "ev_avp")

c1, c2 = st.columns([1, 2])
with c1, card("Correct vs Incorrect", "Hasil prediksi"):
    show(donut([dict(name="Correct", value=p["correct"], color=C["mint"]), dict(name="Incorrect", value=p["incorrect"], color=C["rose"])],
               pct(p["correct"] / (p["correct"] + p["incorrect"]), 1), "benar", 270), "ev_donut")
with c2, card("Prediction Confidence", f"Rata-rata {pct(p['mean_confidence'])} · benar {pct(p['mean_conf_correct'])} · salah {pct(p['mean_conf_incorrect'])} (probabilitas kelas terpilih dari AdaBoost)"):
    show(bars(p["conf_bins"], "range", [dict(key="correct", name="Correct", color=C["mint"]), dict(key="incorrect", name="Incorrect", color=C["rose"])],
              stacked=True, height=270), "ev_conf")

with card():
    section_icon("check", "Prediksi per Sampel", "300 sampel pertama (urutan dataset) — prediksi out-of-fold")
    lab = lambda v: "Positive · Dry Eye" if v == 1 else "Negative · No Dry Eye"
    df = pd.DataFrame([{"#": r["idx"], "Test Fold": r["fold"], "Actual": r["actual"], "Predicted": r["predicted"], "Confidence": r["confidence"],
                        "Result": "Correct" if r["correct"] else "Incorrect"} for r in p["sample"]])
    data_grid(df, "ev_tbl", "predictions_sample", column_filters=True, display={"Actual": lab, "Predicted": lab, "Confidence": pct})
callout("primary", "Cara metrik dihitung", "Semua metrik dihitung dari prediksi nyata model pada data testing di tiap fold (tidak ada angka yang dibuat-buat). "
        "Confidence adalah max(P(+1), P(−1)) dari predict_proba AdaBoost.")
