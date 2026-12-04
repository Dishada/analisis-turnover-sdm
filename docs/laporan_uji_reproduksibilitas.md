# Laporan Singkat Uji Reproduksibilitas

- **Nama Proyek:** Analisis Prediktif Tingkat Burnout dan Turnover Karyawan pada Proyek Teknologi untuk Optimalisasi Retensi Tim Menggunakan Pembelajaran Mesin
- **Repositori:** https://github.com/Dishada/analisis-turnover-sdm
- **Penulis Utama Kode:** Disha Dwi Arandi (2410631250048)
- **Penguji Reproduksibilitas:** Azzahra Putri Berliana (2410631250046)

## 1. Lingkungan Pengujian
Pengujian dilakukan pada lingkungan bersih (*fresh environment*) dengan mengkloning repositori dari GitHub dan menginstal pustaka melalui `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`).

## 2. Langkah Eksekusi yang Diuji
1. Menjalankan skrip audit dan pembersihan dataset mentah (`1.470` baris, `35` atribut) menjadi `data/processed/hr_attrition_cleaned.csv`.
2. Menjalankan analisis eksploratif (EDA) dan rekayasa tiga fitur turunan (`Income_to_Level_Ratio`, `Workload_Stress_Index`, `Company_Tenure_Ratio`).
3. Menjalankan pembagian data terstratifikasi (`70%` latih, `15%` validasi, `15%` uji dengan `random_state=42`) serta pelatihan dan evaluasi model Logistic Regression, Random Forest, dan XGBoost Classifier.

## 3. Hasil dan Perbaikan
- **Kesesuaian Output:** Seluruh metrik evaluasi pada Validation Set, Testing Set, Stratified 5-Fold Cross-Validation, serta evaluasi per segmen (Tabel 1–3 pada artikel) berhasil direproduksi dengan hasil yang identik.
- **Perbaikan Teknis:** Menyesuaikan *path* direktori relatif agar skrip berjalan lintas perangkat serta melengkapi daftar dependensi pada `requirements.txt`.
- **Status:** Lulus uji reproduksibilitas.
