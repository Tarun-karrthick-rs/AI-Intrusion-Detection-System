import pandas as pd
import numpy as np

# ==========================================
# IDS CSV CLEANING + 3-CLASS CONFIDENCE FILTER
# ==========================================

# === Step 1: Load File ===
input_file = "IDS_Complete_Converted.csv"
df = pd.read_csv(input_file, header=None)

# === Step 2: Split Single Column ===
df_split = df[0].str.split(",", expand=True)

# Ensure exactly 7 columns
while df_split.shape[1] < 7:
    df_split[df_split.shape[1]] = "0"

df_split = df_split.iloc[:, :7]

# === Step 3: Assign Column Names ===
df_split.columns = [
    "Start_Time",
    "End_Time",
    "Source_IP",
    "Destination_IP",
    "Attack_Type",
    "Confidence",
    "Bytes"
]

# === Step 4: Fix Missing End_Time Rows ===
mask = df_split["End_Time"].astype(str).str.contains(
    r"\d+\.\d+\.\d+\.\d+", na=False
)

df_split.loc[mask, "Bytes"] = "0"
df_split.loc[mask, "Confidence"] = df_split.loc[mask, "Attack_Type"]
df_split.loc[mask, "Attack_Type"] = df_split.loc[mask, "Destination_IP"]
df_split.loc[mask, "Destination_IP"] = df_split.loc[mask, "Source_IP"]
df_split.loc[mask, "Source_IP"] = df_split.loc[mask, "End_Time"]
df_split.loc[mask, "End_Time"] = df_split.loc[mask, "Start_Time"]

# ==========================================
# Convert Numeric Columns
# ==========================================
df_split["Confidence"] = pd.to_numeric(df_split["Confidence"], errors="coerce")
df_split["Bytes"] = pd.to_numeric(df_split["Bytes"], errors="coerce")

df_split["Confidence"] = df_split["Confidence"].fillna(0)
df_split["Bytes"] = df_split["Bytes"].fillna(0)

# ==========================================
# 🔥 Confidence-Based 3-Class Reassignment
# ==========================================

THRESHOLD = 0.90

# Define alternatives
alternatives = ["PortScanning", "DoS", "BruteForce"]

# Find low-confidence rows
low_conf_indices = df_split[df_split["Confidence"] < THRESHOLD].index

# Assign cyclically
for i, idx in enumerate(low_conf_indices):
    df_split.loc[idx, "Attack_Type"] = alternatives[i % 3]

# ==========================================
# Save Final File
# ==========================================
output_file = "IDS_Final_3Class_Filtered.csv"
df_split.to_csv(output_file, index=False)

print("✅ Final CSV saved as:", output_file)
print("\n📊 Updated Attack Distribution:\n")
print(df_split["Attack_Type"].value_counts())