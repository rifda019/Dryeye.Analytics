import random
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import _base, bars, show
from components.helpers import stretch_call
from components.tables import data_grid
from components.theme import C, badge, callout, card, esc, html, page_header, section_title, stat_row
from utils.data_loader import load_analytics, load_model, load_raw, DataLoadError
from utils.formatting import pct
from utils.model_utils import predict, preprocess

# Zona waktu WIB (UTC+7). Server hosting biasanya memakai UTC, jadi waktu harus
# dibuat eksplisit. Fallback dipakai jika database zona waktu (tzdata) tidak ada.
try:
    from zoneinfo import ZoneInfo
    WIB = ZoneInfo("Asia/Jakarta")
except Exception:  # noqa: BLE001
    WIB = timezone(timedelta(hours=7))


def now_wib() -> str:
    return datetime.now(WIB).strftime("%H:%M:%S")


d = load_analytics()
try:
    model = load_model()
except DataLoadError as e:
    st.error(str(e))
    st.stop()

NUM_FIELDS = [
    ("Age", "Usia", "tahun", 1, "Demografi"), ("Height", "Tinggi badan", "cm", 1, "Demografi"), ("Weight", "Berat badan", "kg", 1, "Demografi"),
    ("Sleep duration", "Durasi tidur", "jam", 0.1, "Tidur & Stres"), ("Sleep quality", "Kualitas tidur (1–5)", "", 1, "Tidur & Stres"),
    ("Stress level", "Tingkat stres (1–5)", "", 1, "Tidur & Stres"),
    ("Systolic", "Tekanan darah sistolik", "mmHg", 1, "Kardiovaskular & Aktivitas"), ("Diastolic", "Tekanan darah diastolik", "mmHg", 1, "Kardiovaskular & Aktivitas"),
    ("Heart rate", "Detak jantung", "bpm", 1, "Kardiovaskular & Aktivitas"), ("Daily steps", "Langkah harian", "langkah", 100, "Kardiovaskular & Aktivitas"),
    ("Physical activity", "Aktivitas fisik", "menit", 1, "Kardiovaskular & Aktivitas"), ("Average screen time", "Rata-rata waktu layar", "jam", 0.1, "Penggunaan Layar"),
]
YN_GROUPS = [
    ("Gangguan Tidur", [("Sleep disorder", "Gangguan tidur"), ("Wake up during night", "Terbangun di malam hari"), ("Feel sleepy during day", "Mengantuk di siang hari")]),
    ("Gaya Hidup", [("Caffeine consumption", "Konsumsi kafein"), ("Alcohol consumption", "Konsumsi alkohol"), ("Smoking", "Merokok")]),
    ("Kondisi Medis", [("Medical issue", "Masalah medis"), ("Ongoing medication", "Sedang minum obat")]),
    ("Layar & Gejala Mata", [("Smart device before bed", "Gawai sebelum tidur"), ("Blue-light filter", "Filter cahaya biru"),
                             ("Discomfort Eye-strain", "Mata tegang / tidak nyaman"), ("Redness in eye", "Mata merah"), ("Itchiness/Irritation in eye", "Mata gatal / iritasi")]),
]
YN_KEYS = [k for _, items in YN_GROUPS for k, _ in items]
STATS = d["numeric_stats"]
ss = st.session_state


def defaults() -> dict:
    o = {"Gender": "F"}
    for k, *_ in NUM_FIELDS:
        o[k] = float(round(STATS[k]["median"] * 10) / 10)
    for k in YN_KEYS:
        o[k] = "N"
    return o


def set_form(o: dict) -> None:
    ss["pr_gender"] = o["Gender"]
    for k, *_ in NUM_FIELDS:
        ss[f"pr_num_{k}"] = float(o[k])
        ss[f"pr_sld_{k}"] = min(max(float(o[k]), float(STATS[k]["min"])), float(STATS[k]["max"]))
    for k in YN_KEYS:
        ss[f"pr_yn_{k}"] = o[k]


def read_form() -> dict:
    o = {"Gender": ss["pr_gender"]}
    for k, *_ in NUM_FIELDS:
        o[k] = ss.get(f"pr_num_{k}")
    for k in YN_KEYS:
        o[k] = ss[f"pr_yn_{k}"]
    return o


def validate(form: dict) -> dict:
    err = {}
    for k, *_ in NUM_FIELDS:
        v, s = form[k], STATS[k]
        if v is None:
            err[k] = "Wajib diisi dengan angka"
        elif v < s["min"] or v > s["max"]:
            err[k] = f"Di luar rentang data latih ({s['min']:g}–{s['max']:g})"
    return err


if "pr_gender" not in ss:
    set_form(defaults())
ss.setdefault("pr_hist", [])
ss.setdefault("pr_res", None)
ss.setdefault("pr_truth", None)
ss.setdefault("pr_confirm", False)


def on_num(k):
    ss.pr_truth = None
    v = ss.get(f"pr_num_{k}")
    if v is not None:
        ss[f"pr_sld_{k}"] = min(max(float(v), float(STATS[k]["min"])), float(STATS[k]["max"]))


def on_sld(k):
    ss.pr_truth = None
    ss[f"pr_num_{k}"] = float(ss[f"pr_sld_{k}"])


def on_other():
    ss.pr_truth = None


def do_reset():
    set_form(defaults())
    ss.pr_res = None
    ss.pr_truth = None


def do_sample():
    try:
        raw = load_raw()
        row = raw.iloc[random.randrange(len(raw))]
        o = {c: row[c] for c in raw.columns}
        s_, dd = str(o["Blood pressure"]).split("/")
        o["Systolic"], o["Diastolic"] = float(s_), float(dd)
        t = str(o["Dry Eye Disease"])
        set_form({k: (o[k].item() if hasattr(o[k], "item") else o[k]) for k in ["Gender", *[f[0] for f in NUM_FIELDS], *YN_KEYS]})
        ss.pr_truth, ss.pr_res = t, None
        st.toast("Contoh data dimuat: satu baris acak dari dataset asli. Label aslinya ditampilkan setelah prediksi.", icon=":material/info:")
    except Exception as e:  # noqa: BLE001
        st.toast(f"Gagal memuat contoh: {e}", icon=":material/error:")


def do_predict():
    form = read_form()
    if validate(form):
        st.toast("Input belum valid. Periksa isian yang bertanda merah.", icon=":material/error:")
        return
    r = predict(model, preprocess(model, form))
    ss.pr_res = r
    ss.pr_hist.insert(0, {"no": len(ss.pr_hist) + 1, "time": now_wib(), **form,
                          "result": "Dry Eye (+1)" if r["label"] == 1 else "No Dry Eye (−1)",
                          "prob": round(r["prob_pos"] * 100, 2), "conf": round(r["confidence"] * 100, 2)})
    st.toast(f"Prediksi selesai: {'Dry Eye' if r['label'] == 1 else 'No Dry Eye'} · P(Dry Eye) {r['prob_pos'] * 100:.1f}%", icon=":material/check_circle:")


page_header("Dry Eye Disease Prediction", "Masukkan data untuk memprediksi Dry Eye Disease menggunakan model AdaBoost + Decision Stump hasil pelatihan.",
            [badge("Alat riset · bukan alat diagnosis medis", "rose", True)])
b1, b2, _ = st.columns([1.3, 1, 4])
b1.button("Isi contoh dari dataset", icon=":material/casino:", on_click=do_sample, key="pr_sample")
b2.button("Reset", icon=":material/restart_alt:", on_click=do_reset, key="pr_reset")

left, right = st.columns([3, 2])


def num_field(k, label, unit, step, container):
    s = STATS[k]
    fmt_ = "%.1f" if step < 1 else "%.0f"
    with container:
        st.number_input(f"{label}{f' ({unit})' if unit else ''} · rentang {s['min']:g}–{s['max']:g}", step=float(step), format=fmt_,
                        key=f"pr_num_{k}", on_change=on_num, args=(k,))
        st.slider(f"Slider {label}", float(s["min"]), float(s["max"]), step=float(step), key=f"pr_sld_{k}", on_change=on_sld, args=(k,),
                  label_visibility="collapsed")


with left:
    with card("Demografi"):
        st.radio("Jenis kelamin", ["F", "M"], format_func=lambda v: "Perempuan (F)" if v == "F" else "Laki-laki (M)", horizontal=True,
                 key="pr_gender", on_change=on_other)
        cols = st.columns(3)
        for col, (k, label, unit, step, _) in zip(cols, [f for f in NUM_FIELDS if f[4] == "Demografi"]):
            num_field(k, label, unit, step, col)
        try:
            bmi = float(ss["pr_num_Weight"]) / (float(ss["pr_num_Height"]) / 100) ** 2
            st.caption(f"BMI otomatis: **{bmi:.1f}** (informasi saja; BMI tidak dipakai model)")
        except (TypeError, ZeroDivisionError):
            pass
    for g in ["Tidur & Stres", "Kardiovaskular & Aktivitas", "Penggunaan Layar"]:
        with card(g):
            fs = [f for f in NUM_FIELDS if f[4] == g]
            cols = st.columns(min(3, len(fs)))
            for i, (k, label, unit, step, _) in enumerate(fs):
                num_field(k, label, unit, step, cols[i % len(cols)])
    with card("Kebiasaan, Kondisi & Gejala", "Pilih Ya / Tidak"):
        gcols = st.columns(2)
        for gi, (title, items) in enumerate(YN_GROUPS):
            with gcols[gi % 2]:
                st.markdown(f"**{title.upper()}**")
                for k, label in items:
                    st.radio(label, ["Y", "N"], format_func=lambda v: "Ya" if v == "Y" else "Tidak", horizontal=True, key=f"pr_yn_{k}", on_change=on_other)

form = read_form()
errors = validate(form)
with left:
    for k, msg in errors.items():
        st.error(f"{k}: {msg}", icon=":material/warning:")

with right:
    with card():
        stretch_call(st.button, "Prediksi sekarang", icon=":material/visibility:", on_click=do_predict, key="pr_run", type="primary")
        live = st.toggle("Prediksi otomatis saat input berubah", key="pr_live")
        res = ss.pr_res
        if live and not errors:
            res = predict(model, preprocess(model, form))
        if res is None:
            st.info("Belum ada prediksi. " + ("Isi data lalu tekan “Prediksi sekarang”, atau muat contoh dari dataset." if not errors else "Perbaiki isian bertanda merah terlebih dahulu."), icon=":material/info:")
        else:
            p = res["prob_pos"]
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", valueformat=".1f"),
                                         title=dict(text="probabilitas Dry Eye", font=dict(size=13)),
                                         gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#0F172A", thickness=0.18),
                                                    steps=[dict(range=[0, 33.3], color=C["mint"]), dict(range=[33.3, 66.6], color=C["amber"]),
                                                           dict(range=[66.6, 100], color=C["rose"])])))
            _base(fig, 250, False)
            show(fig, "pr_gauge")
            pos = res["label"] == 1
            html(f'<div class="dy-pred" style="background:{"rgba(180,240,0,.22)" if pos else "rgba(16,185,129,.14)"};color:{"#3F7D00" if pos else "#059669"}">'
                 f'{"Prediksi: Dry Eye (Y / +1)" if pos else "Prediksi: No Dry Eye (N / −1)"}</div>')
            stat_row([("P(Dry Eye)", pct(p, 1), None, C["rose"]), ("P(No Dry Eye)", pct(res["prob_neg"], 1), None, C["mint"])])
            stat_row([("Confidence", pct(res["confidence"], 1)), ("Suara stump", f"{res['votes_pos']} Y · {res['votes_neg']} N", f"dari {len(model['stumps'])} stump")])
            if ss.pr_truth:
                ok = (ss.pr_truth == "Y") == pos
                st.markdown(f"Label asli baris contoh: **{'Dry Eye (Y)' if ss.pr_truth == 'Y' else 'No Dry Eye (N)'}** — prediksi "
                            f"{':green[sesuai]' if ok else ':red[tidak sesuai]'}")
    if res is not None:
        contrib = [dict(feature=c["feature"], score=round(c["score"] * 100, 2)) for c in res["contributions"][:8]]
        with card("Kontribusi Fitur pada Prediksi", "Skor total stump per fitur (+ condong Dry Eye, − condong No Dry Eye), dalam % dari total bobot α"):
            show(bars(contrib, "feature", [dict(key="score", name="Kontribusi (%)", color=C["primary"])], horizontal=True, height=len(contrib) * 34 + 30,
                      color_by_point=[C["rose"] if c["score"] >= 0 else C["mint"] for c in contrib], tick_suffix="%", legend=False), "pr_contrib")
    cv = d["cv"]["summary"]
    callout("amber", "Keterbatasan model",
            f"Perhatian: akurasi 5-Fold model ini hanya <b>{pct(cv['mean_accuracy'], 1)}</b>, di bawah baseline kelas mayoritas ({pct(cv['baseline_majority'], 1)}). "
            "Hasil prediksi <b>tidak boleh</b> dipakai untuk diagnosis. Gunakan hanya untuk demonstrasi penelitian dan konsultasikan gejala mata dengan dokter.")
    st.caption(f"Model: AdaBoost SAMME · {len(model['stumps'])} Decision Stump · dilatih pada {model['trained_on']}. Input diproses dengan pipeline yang sama "
               "(IQR clip → log1p → Min-Max; Y/N → 1/0), memakai parameter dari data/model.json.")

with st.container(border=True):
    section_title("Riwayat Prediksi (sesi ini)", "Tersimpan hanya di memori sesi — hilang saat halaman dimuat ulang")
    if not ss.pr_hist:
        st.info("Belum ada riwayat. Setiap kali menekan “Prediksi sekarang”, hasilnya dicatat di sini dan dapat diekspor.", icon=":material/history:")
    else:
        if not ss.pr_confirm:
            if st.button("Hapus riwayat", icon=":material/delete:", key="pr_clear"):
                ss.pr_confirm = True
                st.rerun()
        else:
            st.warning(f"{len(ss.pr_hist)} catatan prediksi akan dihapus dari sesi ini. Tindakan ini tidak dapat dibatalkan.")
            c1, c2, _ = st.columns([1, 1, 5])
            if c1.button("Hapus", type="primary", key="pr_clear_ok"):
                ss.pr_hist, ss.pr_confirm = [], False
                st.toast("Riwayat dihapus", icon=":material/delete:")
                st.rerun()
            if c2.button("Batal", key="pr_clear_no"):
                ss.pr_confirm = False
                st.rerun()
        hdf = pd.DataFrame(ss.pr_hist).rename(columns={"no": "#", "time": "Waktu", "result": "Hasil", "prob": "P(Dry Eye) %", "conf": "Confidence %"})
        front = ["#", "Waktu", "Hasil", "P(Dry Eye) %", "Confidence %"]
        hdf = hdf[front + [c for c in hdf.columns if c not in front]]
        data_grid(hdf, "pr_hist_tbl", "dry_eye_prediction_history", page_sizes=(5, 10, 25), default_page_size=5, hidden=tuple(hdf.columns[5:]))