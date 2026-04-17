# ============================================================
#  Credit Card Fraud Detection — Exploratory Data Analysis
#  Author  : V. Arjith
#  Dataset : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# ============================================================

# ── 0. IMPORTS ───────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

# ── Styling ──────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#2e3249",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#9e9e9e",
    "ytick.color":      "#9e9e9e",
    "text.color":       "#e0e0e0",
    "grid.color":       "#1e2235",
    "grid.linestyle":   "--",
    "font.family":      "DejaVu Sans",
})
FRAUD_COLOR  = "#ff4d6d"
NORMAL_COLOR = "#4cc9f0"
ACCENT       = "#f8961e"

# ─────────────────────────────────────────────────────────────
# SECTION 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  CREDIT CARD FRAUD DETECTION — EDA")
print("="*60)

# ➜ Download creditcard.csv from Kaggle and place it here:
CSV_PATH = "creditcard.csv"

try:
    df = pd.read_csv(CSV_PATH)
    print(f"\nDataset loaded  →  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
except FileNotFoundError:
    print(f"\n  '{CSV_PATH}' not found.")
    print("    Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print("    Place creditcard.csv in the same folder as this script, then re-run.\n")
    raise


# ─────────────────────────────────────────────────────────────
# SECTION 2 — BASIC INFO & MISSING VALUES
# ─────────────────────────────────────────────────────────────
print("\n── Dataset Overview ──────────────────────────────────")
print(df.dtypes.to_string())

print("\n── First 5 Rows ──────────────────────────────────────")
print(df.head().to_string())

print("\n── Missing Values ────────────────────────────────────")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "✅  No missing values found.")

print("\n── Basic Statistics (Amount & Time) ──────────────────")
print(df[["Time", "Amount"]].describe().round(2).to_string())


# ─────────────────────────────────────────────────────────────
# SECTION 3 — CLASS DISTRIBUTION
# ─────────────────────────────────────────────────────────────
class_counts = df["Class"].value_counts()
fraud_pct    = class_counts[1] / len(df) * 100
normal_pct   = class_counts[0] / len(df) * 100

print("\n── Class Distribution ────────────────────────────────")
print(f"  Normal (0) : {class_counts[0]:,}  ({normal_pct:.4f} %)")
print(f"  Fraud  (1) : {class_counts[1]:,}  ({fraud_pct:.4f} %)")
print(f"\n Dataset is HIGHLY IMBALANCED — fraud is only {fraud_pct:.2f}% of all transactions.")


# ─────────────────────────────────────────────────────────────
# SECTION 4 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
# Normalize Amount
scaler = StandardScaler()
df["Amount_Scaled"] = scaler.fit_transform(df[["Amount"]])

# Hour of day from Time (seconds from first transaction)
df["Hour"] = (df["Time"] / 3600).astype(int) % 24

fraud  = df[df["Class"] == 1]
normal = df[df["Class"] == 0]


# ─────────────────────────────────────────────────────────────
# FIGURE 1 — CLASS IMBALANCE
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Class Distribution — Fraud vs Normal", fontsize=16, fontweight="bold", color="white", y=1.01)

# Bar chart
bars = axes[0].bar(["Normal (0)", "Fraud (1)"],
                   [class_counts[0], class_counts[1]],
                   color=[NORMAL_COLOR, FRAUD_COLOR], width=0.5, edgecolor="none")
axes[0].set_title("Transaction Count", color="white")
axes[0].set_ylabel("Count")
for bar, val in zip(bars, [class_counts[0], class_counts[1]]):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
                 f"{val:,}", ha="center", va="bottom", color="white", fontsize=11, fontweight="bold")
axes[0].set_ylim(0, class_counts[0] * 1.15)
axes[0].grid(axis="y")

# Pie chart
axes[1].pie([class_counts[0], class_counts[1]],
            labels=[f"Normal\n{normal_pct:.2f}%", f"Fraud\n{fraud_pct:.2f}%"],
            colors=[NORMAL_COLOR, FRAUD_COLOR],
            startangle=90, wedgeprops=dict(edgecolor="#0f1117", linewidth=2),
            textprops=dict(color="white", fontsize=12))
axes[1].set_title("Class Proportion", color="white")

plt.tight_layout()
plt.savefig("fig1_class_distribution.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("\nFig 1 saved → fig1_class_distribution.png")


# ─────────────────────────────────────────────────────────────
# FIGURE 2 — TRANSACTION AMOUNT ANALYSIS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Transaction Amount Analysis", fontsize=16, fontweight="bold", color="white")

# Histogram — Normal
axes[0].hist(normal["Amount"], bins=60, color=NORMAL_COLOR, alpha=0.85, edgecolor="none")
axes[0].set_title("Normal Transactions — Amount", color="white")
axes[0].set_xlabel("Amount ($)")
axes[0].set_ylabel("Frequency")
axes[0].grid(axis="y")

# Histogram — Fraud
axes[1].hist(fraud["Amount"], bins=60, color=FRAUD_COLOR, alpha=0.85, edgecolor="none")
axes[1].set_title("Fraud Transactions — Amount", color="white")
axes[1].set_xlabel("Amount ($)")
axes[1].grid(axis="y")

# Boxplot
bp = axes[2].boxplot([normal["Amount"], fraud["Amount"]],
                     patch_artist=True, widths=0.5,
                     boxprops=dict(facecolor="#1e2235", color="#9e9e9e"),
                     medianprops=dict(color=ACCENT, linewidth=2),
                     whiskerprops=dict(color="#9e9e9e"),
                     capprops=dict(color="#9e9e9e"),
                     flierprops=dict(marker="o", color="#9e9e9e", alpha=0.3, markersize=3))
bp["boxes"][0].set_facecolor(NORMAL_COLOR + "55")
bp["boxes"][1].set_facecolor(FRAUD_COLOR  + "55")
axes[2].set_xticks([1, 2])
axes[2].set_xticklabels(["Normal", "Fraud"])
axes[2].set_title("Amount Distribution by Class", color="white")
axes[2].set_ylabel("Amount ($)")
axes[2].grid(axis="y")

plt.tight_layout()
plt.savefig("fig2_amount_analysis.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("Fig 2 saved → fig2_amount_analysis.png")

# Stats
print(f"\n  Normal  — mean: ${normal['Amount'].mean():.2f}  |  max: ${normal['Amount'].max():.2f}")
print(f"  Fraud   — mean: ${fraud['Amount'].mean():.2f}  |  max: ${fraud['Amount'].max():.2f}")


# ─────────────────────────────────────────────────────────────
# FIGURE 3 — TIME ANALYSIS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle("Transaction Time Analysis", fontsize=16, fontweight="bold", color="white")

axes[0].hist(normal["Time"] / 3600, bins=48, color=NORMAL_COLOR, alpha=0.8, label="Normal",  edgecolor="none")
axes[0].hist(fraud["Time"]  / 3600, bins=48, color=FRAUD_COLOR,  alpha=0.9, label="Fraud",   edgecolor="none")
axes[0].set_title("Transactions Over Time (hours)", color="white")
axes[0].set_xlabel("Hours Elapsed")
axes[0].set_ylabel("Frequency")
axes[0].legend()
axes[0].grid(axis="y")

hour_fraud  = fraud.groupby("Hour").size()
hour_normal = normal.groupby("Hour").size()
axes[1].plot(hour_normal.index, hour_normal.values, color=NORMAL_COLOR, lw=2, label="Normal")
ax2 = axes[1].twinx()
ax2.plot(hour_fraud.index, hour_fraud.values, color=FRAUD_COLOR, lw=2, linestyle="--", label="Fraud")
axes[1].set_title("Hourly Transaction Volume (dual axis)", color="white")
axes[1].set_xlabel("Hour of Day")
axes[1].set_ylabel("Normal Count",  color=NORMAL_COLOR)
ax2.set_ylabel("Fraud Count", color=FRAUD_COLOR)
axes[1].tick_params(axis="y", labelcolor=NORMAL_COLOR)
ax2.tick_params(axis="y", labelcolor=FRAUD_COLOR)
axes[1].grid(axis="y")
fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.45))

plt.tight_layout()
plt.savefig("fig3_time_analysis.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("Fig 3 saved → fig3_time_analysis.png")


# ─────────────────────────────────────────────────────────────
# FIGURE 4 — PCA FEATURE DISTRIBUTIONS (V1–V28)
# ─────────────────────────────────────────────────────────────
pca_features = [f"V{i}" for i in range(1, 29)]

fig, axes = plt.subplots(4, 7, figsize=(22, 14))
fig.suptitle("PCA Feature Distributions — Fraud vs Normal", fontsize=16, fontweight="bold", color="white", y=1.01)
axes = axes.flatten()

for i, feat in enumerate(pca_features):
    axes[i].hist(normal[feat], bins=50, color=NORMAL_COLOR, alpha=0.6, density=True, label="Normal", edgecolor="none")
    axes[i].hist(fraud[feat],  bins=50, color=FRAUD_COLOR,  alpha=0.7, density=True, label="Fraud",  edgecolor="none")
    axes[i].set_title(feat, color="white", fontsize=10)
    axes[i].set_yticks([])
    axes[i].grid(axis="y")

# Hide any leftover axes
for j in range(len(pca_features), len(axes)):
    axes[j].set_visible(False)

handles = [
    plt.Rectangle((0,0),1,1, color=NORMAL_COLOR, alpha=0.7),
    plt.Rectangle((0,0),1,1, color=FRAUD_COLOR,  alpha=0.7),
]
fig.legend(handles, ["Normal", "Fraud"], loc="lower right", fontsize=12)
plt.tight_layout()
plt.savefig("fig4_pca_features.png", dpi=130, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("Fig 4 saved → fig4_pca_features.png")


# ─────────────────────────────────────────────────────────────
# FIGURE 5 — CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────
corr_cols = pca_features + ["Amount_Scaled", "Hour", "Class"]
corr      = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(16, 13))
mask = np.triu(np.ones_like(corr, dtype=bool))   # upper triangle only
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
            linewidths=0.4, linecolor="#0f1117",
            annot=False, ax=ax,
            cbar_kws={"shrink": 0.7, "label": "Correlation"})
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=20, color="white")
plt.tight_layout()
plt.savefig("fig5_correlation_heatmap.png", dpi=130, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("Fig 5 saved → fig5_correlation_heatmap.png")

# Top correlations with Class
class_corr = corr["Class"].drop("Class").abs().sort_values(ascending=False)
print("\n── Top 10 Features Correlated with Fraud ─────────────")
print(class_corr.head(10).round(4).to_string())


# ─────────────────────────────────────────────────────────────
# FIGURE 6 — TOP DISCRIMINATIVE FEATURES (BOX PLOTS)
# ─────────────────────────────────────────────────────────────
top_features = class_corr.head(9).index.tolist()

fig, axes = plt.subplots(3, 3, figsize=(14, 11))
fig.suptitle("Top 9 Discriminative Features — Fraud vs Normal", fontsize=15, fontweight="bold", color="white")
axes = axes.flatten()

for i, feat in enumerate(top_features):
    data_n = normal[feat].dropna()
    data_f = fraud[feat].dropna()
    bp = axes[i].boxplot([data_n, data_f],
                         patch_artist=True, widths=0.4,
                         boxprops=dict(color="#9e9e9e"),
                         medianprops=dict(color=ACCENT, linewidth=2.5),
                         whiskerprops=dict(color="#9e9e9e"),
                         capprops=dict(color="#9e9e9e"),
                         flierprops=dict(marker=".", color="#9e9e9e", alpha=0.2, markersize=2))
    bp["boxes"][0].set_facecolor(NORMAL_COLOR + "44")
    bp["boxes"][1].set_facecolor(FRAUD_COLOR  + "44")
    axes[i].set_xticks([1, 2])
    axes[i].set_xticklabels(["Normal", "Fraud"], fontsize=9)
    axes[i].set_title(feat, color="white", fontsize=11, fontweight="bold")
    axes[i].grid(axis="y")

plt.tight_layout()
plt.savefig("fig6_top_features_boxplot.png", dpi=130, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("Fig 6 saved → fig6_top_features_boxplot.png")


# ─────────────────────────────────────────────────────────────
# FIGURE 7 — STATISTICAL SUMMARY TABLE
# ─────────────────────────────────────────────────────────────
print("\n── Statistical Comparison (Top Features) ─────────────")
summary_rows = []
for feat in top_features:
    summary_rows.append({
        "Feature"      : feat,
        "Normal Mean"  : round(normal[feat].mean(), 3),
        "Fraud Mean"   : round(fraud[feat].mean(), 3),
        "Normal Std"   : round(normal[feat].std(), 3),
        "Fraud Std"    : round(fraud[feat].std(), 3),
        "Corr w/ Class": round(class_corr[feat], 4),
    })
summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))


# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  KEY INSIGHTS")
print("="*60)
print(f"""
  1. CLASS IMBALANCE
     → Only {fraud_pct:.4f}% of {len(df):,} transactions are fraudulent.
       This is critical — naive models will predict all-normal
       and still achieve 99.8% accuracy. Use SMOTE / class weights.

  2. TRANSACTION AMOUNTS
     → Fraud mean  : ${fraud['Amount'].mean():.2f}
       Normal mean : ${normal['Amount'].mean():.2f}
       Fraudsters tend toward mid-range amounts — avoiding
       both very small (suspicious) and very large (flagged) sums.

  3. TIME PATTERNS
     → Fraud is slightly more frequent in off-peak hours
       (late night / early morning) — less human oversight.

  4. MOST DISCRIMINATIVE FEATURES
     → {', '.join(top_features[:5])} show the strongest separation
       between fraud and normal (based on |correlation| with Class).

  5. PCA FEATURES
     → Many V-features show clearly different distributions for
       fraud vs normal, confirming real signal beyond Amount/Time.
""")
