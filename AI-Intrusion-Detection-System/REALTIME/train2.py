import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc

# =========================
# 1️⃣ Load Dataset
# =========================
df = pd.read_csv("IDS_Final_3Class_Filtered.csv")
df = df.dropna()

# =========================
# 2️⃣ Feature Engineering
# =========================

def time_to_seconds(t):
    try:
        h, m, s = map(int, str(t).split(":"))
        return h*3600 + m*60 + s
    except:
        return 0

df["Start_Time"] = df["Start_Time"].apply(time_to_seconds)
df["End_Time"] = df["End_Time"].apply(time_to_seconds)

def ip_to_int(ip):
    try:
        parts = list(map(int, str(ip).split(".")))
        return parts[0]*256**3 + parts[1]*256**2 + parts[2]*256 + parts[3]
    except:
        return 0

df["Source_IP"] = df["Source_IP"].apply(ip_to_int)
df["Destination_IP"] = df["Destination_IP"].apply(ip_to_int)

df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce")
df["Bytes"] = pd.to_numeric(df["Bytes"], errors="coerce")
df = df.fillna(0)

# =========================
# 3️⃣ Encode Target
# =========================
label_encoder = LabelEncoder()
df["Attack_Type"] = label_encoder.fit_transform(df["Attack_Type"])

# =========================
# 4️⃣ Split Data
# =========================
X = df.drop("Attack_Type", axis=1)
y = df["Attack_Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# =========================
# 5️⃣ Train LightGBM
# =========================
model = lgb.LGBMClassifier(
    objective="multiclass",
    num_class=len(np.unique(y)),
    n_estimators=200,
    learning_rate=0.05,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 6️⃣ Evaluation
# =========================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n✅ Accuracy:", accuracy)

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# =========================
# 7️⃣ Blue Confusion Matrix
# =========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =========================
# 8️⃣ ROC Curve (Multi-Class)
# =========================

# Binarize labels
y_test_bin = label_binarize(y_test, classes=np.unique(y))
n_classes = y_test_bin.shape[1]

plt.figure()

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label_encoder.classes_[i]} (AUC = {roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Multi-Class)")
plt.legend()
plt.show()

# =========================
# 9️⃣ Save Model
# =========================
model.booster_.save_model("lightgbm_ids_model.txt")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\n💾 Model saved as lightgbm_ids_model.txt")
print("💾 Label encoder saved as label_encoder.pkl")