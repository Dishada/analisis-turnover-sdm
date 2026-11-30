import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/hr_attrition_cleaned.csv")

for col, fn in [("OverTime", "eda_overtime_attrition.csv"), ("WorkLifeBalance", "eda_wlb_attrition.csv")]:
    ct = pd.crosstab(df[col], df["Attrition"])
    ct["Total"] = ct.sum(axis=1)
    ct["Attrition_Rate_Pct"] = (ct["Yes"] / ct["Total"] * 100).round(2)
    ct.to_csv(f"tables/{fn}")

dept = df.groupby("Department", as_index=False).agg(Total=("Attrition_Flag", "count"), Resign=("Attrition_Flag", "sum"), Rate=("Attrition_Flag", lambda x: round(x.mean()*100, 2))).sort_values("Rate")
role = df.groupby("JobRole", as_index=False).agg(Total=("Attrition_Flag", "count"), Resign=("Attrition_Flag", "sum"), Rate=("Attrition_Flag", lambda x: round(x.mean()*100, 2))).sort_values("Rate")
dept.to_csv("tables/eda_department_attrition.csv", index=False)
role.to_csv("tables/eda_jobrole_attrition.csv", index=False)

NAVY, TEAL, CORAL = "#1E3A8A", "#0D9488", "#E11D48"

# Grafik 1
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
tc = df["Attrition"].value_counts().reindex(["No", "Yes"])
a1.bar(["Bertahan (No)", "Keluar (Yes)"], tc.values, color=[TEAL, CORAL], width=0.5)
a1.set_title("Distribusi Target (Attrition)", fontweight="bold")
ot = pd.read_csv("tables/eda_overtime_attrition.csv", index_col=0)
no_p = [ot.loc[k, "No"]/ot.loc[k, "Total"]*100 for k in ["No", "Yes"]]
yes_p = [ot.loc[k, "Yes"]/ot.loc[k, "Total"]*100 for k in ["No", "Yes"]]
a2.bar(["Tidak Lembur", "Lembur"], no_p, width=0.5, label="No", color=TEAL)
a2.bar(["Tidak Lembur", "Lembur"], yes_p, width=0.5, bottom=no_p, label="Yes", color=CORAL)
a2.set_title("Attrition vs Status Lembur (%)", fontweight="bold"); a2.legend()
plt.tight_layout(); plt.savefig("figures/fig1_target_overtime.png"); plt.close()

# Grafik 2
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
wlb = pd.read_csv("tables/eda_wlb_attrition.csv", index_col=0)
a1.bar(wlb.index.astype(str), wlb["Attrition_Rate_Pct"], color=[CORAL, NAVY, TEAL, NAVY][:len(wlb)], width=0.5)
a1.set_title("Attrition per Work-Life Balance (%)", fontweight="bold")
bp = a2.boxplot([df[df["Attrition"]=="No"]["DistanceFromHome"], df[df["Attrition"]=="Yes"]["DistanceFromHome"]], tick_labels=["No", "Yes"], patch_artist=True)
for p, c in zip(bp["boxes"], [TEAL, CORAL]): p.set_facecolor(c)
a2.set_title("Sebaran Jarak Rumah ke Kantor", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig2_wlb_distance.png"); plt.close()

# Grafik 3
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300, gridspec_kw={"width_ratios": [1, 1.4]})
a1.barh(dept["Department"], dept["Rate"], color=[TEAL, NAVY, CORAL])
a1.set_title("Attrition per Departemen (%)", fontweight="bold")
a2.barh(role["JobRole"], role["Rate"], color=CORAL)
a2.set_title("Peringkat Attrition per JobRole (%)", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig3_dept_jobrole.png"); plt.close()

# Grafik 4 (otomatis pilih kolom numerik saja)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
num_df = df.select_dtypes(include="number").drop(columns=["Attrition_Flag"], errors="ignore")
corrs = num_df.corrwith(df["Attrition_Flag"]).dropna().sort_values()
a1.barh(corrs.index, corrs.values, color=[TEAL if v < 0 else CORAL for v in corrs.values])
a1.set_title("Korelasi Variabel Numerik vs Attrition", fontweight="bold")
inc = df.groupby("Attrition")["MonthlyIncome"].agg(["mean", "median"]).reindex(["No", "Yes"])
a2.bar([-0.17, 0.83], inc["mean"], width=0.34, label="Mean", color=NAVY)
a2.bar([0.17, 1.17], inc["median"], width=0.34, label="Median", color=TEAL)
a2.set_xticks([0, 1]); a2.set_xticklabels(["No", "Yes"]); a2.set_title("MonthlyIncome (USD)", fontweight="bold"); a2.legend()
plt.tight_layout(); plt.savefig("figures/fig4_correlation_outliers.png"); plt.close()

print("[4/4] Selesai! Seluruh tabel (tables/) dan 4 grafik PNG (figures/) berhasil dibuat.")