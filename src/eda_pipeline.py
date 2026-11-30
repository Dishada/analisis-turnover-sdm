import hashlib, json, os, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Buat struktur folder proyek
for folder in ["data/raw", "data/processed", "src", "figures", "tables", "docs"]:
    os.makedirs(folder, exist_ok=True)

# 2. Akuisisi data otomatis & SHA-256 Checksum -> data/raw/
REPO_API = "https://api.github.com/repos/shantanu1109/IBM-HR-Analytics-Employee-Attrition-and-Performance-Prediction/git/trees/{branch}?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/shantanu1109/IBM-HR-Analytics-Employee-Attrition-and-Performance-Prediction/{branch}/{path}"

raw_csv_url = None
for branch in ["main", "master"]:
    try:
        req = urllib.request.Request(REPO_API.format(branch=branch), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            tree = json.loads(resp.read().decode("utf-8")).get("tree", [])
            csv_files = [i["path"] for i in tree if i["path"].lower().endswith(".csv")]
            if csv_files:
                raw_csv_url = RAW_BASE.format(branch=branch, path=csv_files[0])
                break
    except Exception:
        continue

raw_path = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
urllib.request.urlretrieve(raw_csv_url, raw_path)

with open(raw_path, "rb") as f:
    sha256_hash = hashlib.sha256(f.read()).hexdigest()

pd.DataFrame([{
    "Dataset": "IBM HR Analytics Employee Attrition",
    "Sumber_URL": raw_csv_url,
    "File_Lokal": raw_path,
    "SHA256_Checksum": sha256_hash
}]).to_csv("tables/acquisition_metadata.csv", index=False)
print(f"[1/4] Data mentah tersimpan | SHA-256: {sha256_hash}")

# 3. Data Profiling -> tables/data_profiling_summary.csv
df_raw = pd.read_csv(raw_path)
pd.DataFrame({
    "Nama_Variabel": df_raw.columns,
    "Tipe_Data": df_raw.dtypes.astype(str).values,
    "Jumlah_Null": df_raw.isna().sum().values,
    "Jumlah_Unik": df_raw.nunique().values
}).to_csv("tables/data_profiling_summary.csv", index=False)
print(f"[2/4] Profiling selesai ({df_raw.shape[0]} baris x {df_raw.shape[1]} kolom)")

# 4. Cleaning & Transformasi -> data/processed/hr_attrition_cleaned.csv
drop_cols = [c for c in ["EmployeeCount", "Over18", "StandardHours"] if c in df_raw.columns]
df_clean = df_raw.drop(columns=drop_cols)
df_clean["Attrition_Flag"] = df_clean["Attrition"].map({"Yes": 1, "No": 0})
df_clean["OverTime_Flag"] = df_clean["OverTime"].map({"Yes": 1, "No": 0})
df_clean["DistanceCategory"] = pd.cut(df_clean["DistanceFromHome"], [0, 5, 15, 100], labels=["Dekat (1-5)", "Sedang (6-15)", "Jauh (>15)"])

df_clean.to_csv("data/processed/hr_attrition_cleaned.csv", index=False)
print(f"[3/4] Data bersih tersimpan ({df_clean.shape[0]} baris x {df_clean.shape[1]} kolom)")

# 5. Ekspor Tabel EDA -> tables/
ct_ot = pd.crosstab(df_clean["OverTime"], df_clean["Attrition"])
ct_ot["Total"] = ct_ot.sum(axis=1)
ct_ot["Attrition_Rate_Pct"] = (ct_ot["Yes"] / ct_ot["Total"] * 100).round(2)
ct_ot.to_csv("tables/eda_overtime_attrition.csv")

ct_wlb = pd.crosstab(df_clean["WorkLifeBalance"], df_clean["Attrition"])
ct_wlb["Total"] = ct_wlb.sum(axis=1)
ct_wlb["Attrition_Rate_Pct"] = (ct_wlb["Yes"] / ct_wlb["Total"] * 100).round(2)
ct_wlb.to_csv("tables/eda_wlb_attrition.csv")

dept_df = df_clean.groupby("Department", as_index=False).agg(
    Total_Karyawan=("Attrition_Flag", "count"),
    Jumlah_Resign=("Attrition_Flag", "sum"),
    Attrition_Rate_Pct=("Attrition_Flag", lambda x: round(x.mean() * 100, 2))
).sort_values("Attrition_Rate_Pct")
dept_df.to_csv("tables/eda_department_attrition.csv", index=False)

role_df = df_clean.groupby("JobRole", as_index=False).agg(
    Total_Karyawan=("Attrition_Flag", "count"),
    Jumlah_Resign=("Attrition_Flag", "sum"),
    Attrition_Rate_Pct=("Attrition_Flag", lambda x: round(x.mean() * 100, 2))
).sort_values("Attrition_Rate_Pct")
role_df.to_csv("tables/eda_jobrole_attrition.csv", index=False)

# 6. Visualisasi EDA -> figures/
NAVY, TEAL, CORAL, SLATE = "#1E3A8A", "#0D9488", "#E11D48", "#64748B"

# Grafik 1: Target & OverTime
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
tc = df_clean["Attrition"].value_counts().reindex(["No", "Yes"])
b1 = ax1.bar(["Bertahan (No)", "Keluar (Yes)"], tc.values, color=[TEAL, CORAL], width=0.5)
ax1.set_title("Distribusi Kelas Target (Attrition)", fontweight="bold")
ax1.set_ylim(0, 1450)
ax1.spines[["top", "right"]].set_visible(False)
for b, cnt in zip(b1, tc.values):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 25, f"{cnt:,} ({cnt/len(df_clean)*100:.2f}%)", ha="center", fontweight="bold")

no_p = [ct_ot.loc[k, "No"] / ct_ot.loc[k, "Total"] * 100 for k in ["No", "Yes"]]
yes_p = [ct_ot]