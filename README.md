# Analisis Prediktif Tingkat Burnout dan Turnover Karyawan pada Proyek Teknologi

Repositori resmi **Kelompok 2** (Program Studi Sistem Informasi, Fakultas Ilmu Komputer, Universitas Singaperbangsa Karawang) untuk Proyek Akhir Analisis Data Publik – Pengantar Big Data.

## Anggota Kelompok
* **Azzahra Putri Berliana** (`2410631250046`)
* **Disha Dwi Arandi** (`2410631250048`)

## Sumber & Lisensi Dataset
* **Dataset:** IBM HR Analytics Employee Attrition & Performance Prediction (1.470 observasi karyawan, 35 atribut awal)
* **Sumber:** [Kaggle – pavansubhasht/ibm-hr-analytics-attrition-dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
* **Lisensi:** Domain Publik (`CC0`), tanpa informasi identitas pribadi (PII)

## Struktur Repositori
* `data/raw/` : Dataset mentah asli (`WA_Fn-UseC_-HR-Employee-Attrition.csv`) tanpa modifikasi.
* `data/processed/` : Dataset bersih hasil *profiling* (`hr_attrition_cleaned.csv`).
* `src/train_evaluate_tugas3.py` : Skrip utama *end-to-end* untuk *stratified split* 70/15/15 (`random_state=42`), rekayasa fitur bebas *data leakage*, pemodelan (Logistic Regression, Random Forest, XGBoost), Stratified 5-Fold CV, evaluasi segmen, dan audit *fairness*.
* `tables/` : Luaran tabel metrik evaluasi, prediksi uji, analisis *error*, evaluasi segmen, dan audit *fairness* (`.csv`).
* `figures/` : Luaran grafik kurva ROC/PR, *confusion matrix*, *feature importance*, dan evaluasi segmen (`.png`).
* `docs/milestones/tugas-3/` : Log eksperimen otomatis (`experiment_log.md`) dan metadata parameter (`experiment_metadata.json`).
* `article/` : Naskah artikel ilmiah final kelompok (`Artikel Final_Kelompok 2_Project Akhir.pdf`).

## Petunjuk Reproduksi
1. Instal seluruh dependensi pustaka Python:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan skrip pemodelan dan evaluasi dari direktori utama:
   ```bash
   python src/train_evaluate_tugas3.py
   ```
3. Hasil tabel otomatis tersimpan di folder `tables/` dan grafik visualisasi di folder `figures/`.