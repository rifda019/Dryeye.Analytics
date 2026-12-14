# DryEye Analytics — Streamlit

Konversi dashboard **dryeye-dashboard** (React + TypeScript + Vite + Tailwind) menjadi aplikasi **Python Streamlit**.
Tidak memerlukan Node.js, npm, maupun build frontend. Isi data, algoritma, dan hasil perhitungan **tidak diubah** — hanya lapisan UI yang diganti.

## Menjalankan (Windows)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
(macOS/Linux: `source venv/bin/activate`.) Butuh Python 3.10+ dan Streamlit ≥ 1.42. Aplikasi terbuka di http://localhost:8501.

## Struktur

```
dryeye-streamlit/
├── app.py                  # entrypoint: tema, memuat data, navigasi, sidebar
├── requirements.txt        # streamlit, pandas, numpy, plotly, openpyxl
├── .streamlit/config.toml  # tema cerah biru/cyan
├── views/                  # 13 halaman (1 file = 1 halaman React)
├── components/             # theme (CSS/KPI/kartu), charts (Plotly), tables (DataGrid), model_viz, sidebar, helpers
├── utils/                  # data_loader, model_utils (inferensi AdaBoost), upload (validasi + pipeline unggahan), bp, feature_summary, formatting
├── assets/styles.css
├── data/                   # analytics.json, raw.json, processed.json, model.json (IDENTIK dengan aslinya, byte-per-byte)
├── ml/                     # run_pipeline.py + Dry_Eye_Dataset.xlsx + requirements.txt (opsional: hitung ulang)
└── tests/test_logic.py     # uji paritas prediksi vs scikit-learn & konsistensi data
```
Folder halaman bernama `views/` (bukan `pages/`) agar tidak bentrok dengan auto-discovery `pages/` bawaan Streamlit; navigasi memakai `st.navigation`.

## Pemetaan React → Streamlit

| React | Streamlit |
|---|---|
| `App.tsx` (router) + `lib/nav.ts` | `app.py` + `components/sidebar.py` (`st.navigation`, 13 halaman, urutan & nama sama) |
| `pages/Overview.tsx` … `About.tsx` | `views/overview.py` … `views/about.py` |
| `pages/DataVisualization.tsx` + `pages/visualization/*` (8 sub-tab) | `views/data_visualization.py` (`st.tabs`: Numerical, Categorical, Target, Target-Based, Correlation, Significance, Cramér's V, Aggregation) |
| `components/charts/*` (Recharts, Heatmap, BoxPlot) | `components/charts.py` (Plotly) |
| `components/tables/DataGrid.tsx`, `DatasetTable.tsx` | `components/tables.py` (cari, filter kolom `>30` / `<=5` / `20-40`, pilih kolom, urut, pagination, pilih baris, ekspor CSV/Excel) |
| `components/model/ConfusionMatrix.tsx`, `DecisionTree.tsx` | `components/model_viz.py` (HTML + SVG) |
| `components/ui/*`, `layout/*`, `viz/*` | `components/theme.py` + `assets/styles.css` |
| `context/DataContext.tsx` (fetch JSON) | `utils/data_loader.py` (`st.cache_data`, kunci cache memuat mtime file) |
| `lib/predict.ts` | `utils/model_utils.py` (port 1:1) |
| `lib/export.ts` | `st.download_button` (CSV dengan BOM, Excel, JSON) |
| Toast, Modal konfirmasi | `st.toast`, konfirmasi dua langkah |
| Tema gelap | mengikuti tema Streamlit (menu ⋮ → Settings) |

## Status konversi

**Berhasil dikonversi:** seluruh 13 halaman dan 8 sub-tab visualisasi; semua grafik (donut, bar, line/area, histogram+KDE, heatmap korelasi, boxplot, gauge, confusion matrix, decision stump); semua tabel dengan pencarian/filter/urut/pagination/ekspor; form Prediksi dengan validasi rentang, slider+angka, contoh acak dari dataset, mode otomatis, kontribusi fitur, riwayat sesi + ekspor; unduh seluruh hasil JSON; pencarian halaman.

**Perbedaan tampilan yang tidak mengubah isi/angka:**
- Tema: gradasi deep blue – putih dengan aksen hijau stabilo cerah dan latar berpola (titik, lingkaran, gelombang); semua emoji diganti ikon (Material Symbols untuk menu/tombol, set ikon SVG untuk kartu dan header); animasi (framer-motion) dan klik-header untuk sorting diganti kontrol Streamlit (menu *Urutkan* + arah).
- Klik baris → detail dilakukan dengan kotak centang baris (Dataset Explorer, Decision Stump). Pemilihan baris berlaku per halaman tabel.
- Pita "Preprocessing" bukan tautan-gulir; tiap tahap adalah expander (ada tombol Buka/Tutup semua).
- Heatmap korelasi memakai label fitur lengkap dan hover Plotly; "Brush" Recharts diganti range-slider Plotly.
- Excel dibuat saat tombol *Siapkan Excel* ditekan (agar aplikasi tetap cepat).

**Belum diverifikasi:** tampilan visual di browser dan pemanggilan Streamlit/Plotly/imbalanced-learn yang sebenarnya belum dijalankan oleh pembuat konversi (uji dilakukan dengan Streamlit tiruan dan uji logika murni). Jalankan aplikasi dan laporkan bila ada grafik/elemen yang tidak muncul.

## Unggah dataset sendiri

Di sidebar, panel **Sumber data** menerima file `.xlsx`, `.xls`, atau `.csv` dari komputer. Format harus sama dengan dataset bawaan: **25 fitur + 1 target** (`Dry Eye Disease`), termasuk kolom `Blood pressure` berformat `sistolik/diastolik`. File divalidasi (kolom wajib, nilai Y/N, rentang, minimal 200 baris), lalu **pipeline yang sama** (`ml/run_pipeline.py`: preprocessing, SMOTE, AdaBoost + Decision Stump, 5-Fold CV, evaluasi, feature importance) dijalankan ulang dan seluruh halaman memakai hasilnya. Proses memakan waktu sekitar 1–3 menit. Tombol *Kembali ke data bawaan* mengembalikan ke data semula. File template tersedia di sidebar. Fitur ini memerlukan `scipy`, `scikit-learn`, dan `imbalanced-learn` (sudah ada di `requirements.txt`). Hasil unggahan hanya disimpan di sesi browser, tidak menimpa `data/*.json`.

## Hitungan fitur & Blood pressure

Pada data mentah: **25 fitur + 1 target** (11 numerik termasuk Blood pressure, 14 kategorikal = Gender + 13 Y/N). Pada preprocessing, Blood pressure dipecah menjadi **Systolic** dan **Diastolic** sehingga model memakai 26 fitur. Tabel *Hasil Preprocessing* menampilkan Blood pressure asli, nilai Systolic/Diastolic hasil pisah, dan nilai berskala 0–1; modul `utils/bp.py` menghitung ulang skala dari kolom asli dan mencocokkannya dengan tabel hasil (pada dataset bawaan: 40.000 nilai cocok, 0 selisih).

## Data & perhitungan

Seluruh angka (profiling, statistik, korelasi, chi-square, preprocessing, SMOTE, AdaBoost 5-Fold, evaluasi, stump, feature importance) dibaca dari `data/*.json` yang dihasilkan `ml/run_pipeline.py` — sama seperti aplikasi React. Halaman Prediksi memakai `data/model.json` (50 stump) dengan logika yang sama dengan `predict.ts`.

Untuk menghitung ulang (opsional): `pip install -r ml/requirements.txt` lalu `python ml/run_pipeline.py`. Satu-satunya perubahan pada skrip adalah path keluaran: `public/data` → `data`.

## Pengujian

```bat
python tests\test_logic.py
```
Memverifikasi: prediksi Python identik dengan scikit-learn (300 baris paritas, selisih probabilitas < 1e-9), pra-pemrosesan data mentah = `processed.json`, dan konsistensi confusion matrix gabungan dengan hasil per fold.
