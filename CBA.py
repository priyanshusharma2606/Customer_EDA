# ============================
# 0. Imports & Config
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ============================
# 1. Load data
# ============================
# Update the paths to where you stored the UCI Online Retail II CSVs
path_2009_2010_11 = "online_retail.csv"
df = pd.read_csv(path_2009_2010_11, encoding="ISO-8859-1")
print("Shape after reading:", df.shape)
df.head()

# ============================
# 2. Basic cleaning & preprocessing
# ============================

# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
print(df.info())
print(df.head(10))

# Remove rows without CustomerID (cannot do customer-level analysis otherwise)
df = df[~df["CustomerID"].isna()]
print(df.info())
print(df.head(10))
#=============================================
# Explanation:
    # df["CustomerID"].isna() creates a Boolean Series that is True where CustomerID is NaN 
    # / missing and False otherwise.
    # ~df["CustomerID"].isna() inverts that, so it becomes True where CustomerID is not 
    # missing and False where it is missing.
    # df[ ... ] uses this Boolean mask to filter rows
    # so df = df[~df["CustomerID"].isna()] overwrites df with only those rows 
    # that have a valid (non-null) CustomerID
#=============================================



# Remove canceled orders (InvoiceNo starting with 'C')
# Explanation:
    # - In this dataset canceled invoices are marked with invoice numbers that begin with 'C' (e.g., 'C12345').
    # - We convert InvoiceNo to string and check whether it starts with 'C' (case-insensitive) so that
    #   numeric or mixed-type invoice numbers are handled correctly.
    # - The expression df[~df] uses the inverted df (~) to keep only rows that are NOT canceled.
    # - Note: alternatively you can use df['InvoiceNo'].str.startswith('C', na=False) if InvoiceNo is already a string.

# Use case-insensitive check to be robust to 'c' vs 'C'
df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")]

# Remove negative or zero quantities and prices
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Create total revenue per line
df["LineTotal"] = df["Quantity"] * df["UnitPrice"]

print("Shape after cleaning:", df.shape)
df.describe(include="all")

# ============================
# 3. Handle outliers (simple approach)
# ============================
# Cap extreme quantities and line totals at 99th percentile
q_qty = df["Quantity"].quantile(0.99)
q_total = df["LineTotal"].quantile(0.99)

df["Quantity_capped"] = np.where(df["Quantity"] > q_qty, q_qty, df["Quantity"])
df["LineTotal_capped"] = np.where(df["LineTotal"] > q_total, q_total, df["LineTotal"])

# ============================
# 4. Exploratory Data Analysis (EDA)
# ============================

# 4.1 Revenue over time (monthly)
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
monthly_revenue = df.groupby("InvoiceMonth")["LineTotal"].sum().reset_index()

plt.figure()
sns.lineplot(data=monthly_revenue, x="InvoiceMonth", y="LineTotal")
plt.title("Monthly Revenue Over Time")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4.2 Top countries by revenue (excluding UK for variety)
country_revenue = (
    df.groupby("Country")["LineTotal"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

plt.figure()
sns.barplot(
    data=country_revenue.iloc[1:11],
    x="LineTotal",
    y="Country",
    palette="viridis"
)
plt.title("Top 10 Countries by Revenue (excluding top country)")
plt.xlabel("Revenue")
plt.ylabel("Country")
plt.tight_layout()
plt.show()

# 4.3 Distribution of order values
order_value = df.groupby("InvoiceNo")["LineTotal"].sum().reset_index()

plt.figure()
sns.histplot(order_value["LineTotal"], bins=50, kde=True)
plt.xlim(0, order_value["LineTotal"].quantile(0.99))
plt.title("Distribution of Order Values")
plt.xlabel("Order Value")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ============================
# 5. RFM (Recency, Frequency, Monetary) analysis
# ============================

# Define snapshot date as one day after the last invoice date
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("LineTotal", "sum"),
).reset_index()

rfm.head()

# 5.1 RFM distribution plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(rfm["Recency"], bins=30, ax=axes[0], kde=False)
axes[0].set_title("Recency (days)")
axes[0].set_xlabel("Days since last purchase")

sns.histplot(rfm["Frequency"], bins=30, ax=axes[1], kde=False)
axes[1].set_title("Frequency (# invoices)")
axes[1].set_xlabel("Number of invoices")

sns.histplot(rfm["Monetary"], bins=30, ax=axes[2], kde=False)
axes[2].set_xlim(0, rfm["Monetary"].quantile(0.99))
axes[2].set_title("Monetary (Revenue)")
axes[2].set_xlabel("Total revenue")

plt.tight_layout()
plt.show()

# ============================
# 6. RFM scoring & segmentation (3 segments)
# ============================

# Quartile-based scoring: 1 (worst) to 4 (best)
rfm["R_score"] = pd.qcut(rfm["Recency"], 4, labels=[4, 3, 2, 1])  # lower recency = better
rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4])
rfm["M_score"] = pd.qcut(rfm["Monetary"], 4, labels=[1, 2, 3, 4])

rfm["R_score"] = rfm["R_score"].astype(int)
rfm["F_score"] = rfm["F_score"].astype(int)
rfm["M_score"] = rfm["M_score"].astype(int)

rfm["RFM_Score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

# Create 3 segments based on RFM_Score tertiles
rfm["Segment"] = pd.qcut(rfm["RFM_Score"], 3, labels=["Low value", "Mid value", "High value"])

rfm.head()

# Check segment sizes and average metrics
segment_summary = rfm.groupby("Segment").agg(
    Customers=("CustomerID", "nunique"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
).reset_index()

segment_summary

# Visualize segment monetary value
plt.figure()
sns.barplot(
    data=segment_summary,
    x="Segment",
    y="Avg_Monetary",
    order=["Low value", "Mid value", "High value"],
    palette="Blues"
)
plt.title("Average Monetary Value by Segment")
plt.xlabel("Segment")
plt.ylabel("Average Revenue")
plt.tight_layout()
plt.show()

# ============================
# 7. Churn risk indicators
# ============================

# Simple rule-based churn risk:
# - High risk: high recency (not purchased for long), low frequency, low monetary
# - Medium: middle values
# - Low: recent and frequent

# Use quantiles to define thresholds
rec_high = rfm["Recency"].quantile(0.75)
freq_low = rfm["Frequency"].quantile(0.25)
mon_low = rfm["Monetary"].quantile(0.25)

def churn_risk(row):
    if (row["Recency"] >= rec_high) and (row["Frequency"] <= freq_low) and (row["Monetary"] <= mon_low):
        return "High risk"
    elif (row["Recency"] >= rec_high) or (row["Frequency"] <= freq_low):
        return "Medium risk"
    else:
        return "Low risk"

rfm["ChurnRisk"] = rfm.apply(churn_risk, axis=1)

churn_summary = rfm.groupby("ChurnRisk").agg(
    Customers=("CustomerID", "nunique"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
).reset_index()

churn_summary

plt.figure()
sns.countplot(data=rfm, x="ChurnRisk", order=["Low risk", "Medium risk", "High risk"])
plt.title("Customer Count by Churn Risk")
plt.xlabel("Churn Risk")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# ============================
# 8. Repeat purchase behavior & CLV proxy
# ============================

# Repeat vs one-time customers
rfm["IsRepeat"] = np.where(rfm["Frequency"] > 1, "Repeat", "One-time")

repeat_summary = rfm.groupby("IsRepeat").agg(
    Customers=("CustomerID", "nunique"),
    Avg_Monetary=("Monetary", "mean"),
    Avg_Recency=("Recency", "mean")
).reset_index()

repeat_summary

plt.figure()
sns.barplot(data=repeat_summary, x="IsRepeat", y="Avg_Monetary", palette="Set2")
plt.title("Average Monetary Value: Repeat vs One-time Customers")
plt.xlabel("Customer Type")
plt.ylabel("Average Revenue")
plt.tight_layout()
plt.show()

# Simple CLV proxy: Monetary * (Frequency / Recency_normalized)
# Avoid division by zero using max(Recency, 1)
rfm["Recency_norm"] = rfm["Recency"].clip(lower=1)
rfm["CLV_proxy"] = rfm["Monetary"] * (rfm["Frequency"] / rfm["Recency_norm"])

# Check top customers by CLV proxy
top_clv = rfm.sort_values("CLV_proxy", ascending=False).head(10)
top_clv

# ============================
# 9. Export key outputs (optional for portfolio)
# ============================

rfm.to_csv("customer_rfm_segments_churn.csv", index=False)
segment_summary.to_csv("segment_summary.csv", index=False)
churn_summary.to_csv("churn_summary.csv", index=False)
repeat_summary.to_csv("repeat_summary.csv", index=False)

print("Exported summary CSV files for documentation / portfolio.")
