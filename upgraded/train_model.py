"""
Multi-Algorithm Training Pipeline — v2.1 (+ Deep Learning / ANN)
Instagram Fake Account Detector

Compares:
  Logistic Regression · Decision Tree · Random Forest
  SVM · KNN · XGBoost · ANN (Multi-Layer Perceptron)

Selects best model for deployment.
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier          # ANN
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  MULTI-ALGORITHM + ANN FAKE ACCOUNT DETECTION TRAINING PIPELINE")
print("=" * 65)

# 1. Load / Generate Dataset
try:
    df = pd.read_csv("instagram_data.csv")
    print(f"\nLoaded dataset: {len(df)} records")
except FileNotFoundError:
    print("\nGenerating synthetic dataset...")
    np.random.seed(42)
    n = 1000
    real_followers    = np.random.randint(500, 200000, n // 2)
    real_following    = np.random.randint(200, 2000,   n // 2)
    real_posts        = np.random.randint(30, 1500,    n // 2)
    real_private      = np.random.choice([0, 1], n // 2, p=[0.6, 0.4])
    real_bio_len      = np.random.randint(50, 150,     n // 2)
    real_has_pic      = np.ones(n // 2, dtype=int)
    real_username_len = np.random.randint(5, 15,       n // 2)
    real_nums         = np.random.randint(0, 2,        n // 2)
    fake_followers    = np.random.randint(0, 200,      n // 2)
    fake_following    = np.random.randint(2000, 7500,  n // 2)
    fake_posts        = np.random.randint(0, 10,       n // 2)
    fake_private      = np.random.choice([0, 1], n // 2, p=[0.8, 0.2])
    fake_bio_len      = np.random.randint(0, 20,       n // 2)
    fake_has_pic      = np.random.choice([0, 1], n // 2, p=[0.6, 0.4])
    fake_username_len = np.random.randint(10, 25,      n // 2)
    fake_nums         = np.random.randint(3, 8,        n // 2)
    df = pd.DataFrame({
        "followers":        np.concatenate([real_followers, fake_followers]),
        "following":        np.concatenate([real_following, fake_following]),
        "posts":            np.concatenate([real_posts, fake_posts]),
        "is_private":       np.concatenate([real_private, fake_private]),
        "bio_length":       np.concatenate([real_bio_len, fake_bio_len]),
        "has_profile_pic":  np.concatenate([real_has_pic, fake_has_pic]),
        "username_length":  np.concatenate([real_username_len, fake_username_len]),
        "nums_in_username": np.concatenate([real_nums, fake_nums]),
        "label":            np.concatenate([np.zeros(n//2,dtype=int), np.ones(n//2,dtype=int)])
    })
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("instagram_data.csv", index=False)
    print(f"Generated {len(df)} records")

# 2. Feature Engineering
def engineer_features(df):
    df = df.copy()
    df["follower_following_ratio"] = df["followers"] / (df["following"] + 1)
    df["posts_per_follower"]       = df["posts"]     / (df["followers"] + 1)
    return df

df = engineer_features(df)
FEATURE_COLS = [
    "followers", "following", "posts", "is_private",
    "bio_length", "has_profile_pic", "username_length",
    "nums_in_username", "follower_following_ratio", "posts_per_follower"
]
available = [c for c in FEATURE_COLS if c in df.columns]
X = df[available]
y = df["label"]

# 3. Split & Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
X_all_s   = scaler.transform(X)

# 4. Model Definitions
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(probability=True, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "XGBoost":             XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                          random_state=42, eval_metric='logloss'),
    "ANN (Deep Learning)": MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu', solver='adam', alpha=0.001,
        batch_size=32, learning_rate='adaptive', max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=15, random_state=42, verbose=False
    ),
}

# 5. Train & Evaluate
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\n" + "-" * 70)
print(f"{'Algorithm':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6} {'Time':>7}")
print("-" * 70)

for name, clf in models.items():
    t0 = time.time()
    clf.fit(X_train_s, y_train)
    elapsed = time.time() - t0
    y_pred  = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s)[:, 1]
    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, zero_division=0)
    rec   = recall_score(y_test, y_pred, zero_division=0)
    f1    = f1_score(y_test, y_pred, zero_division=0)
    auc   = roc_auc_score(y_test, y_proba)
    cv_sc = cross_val_score(clf, X_all_s, y, cv=cv, scoring='f1').mean()
    results[name] = {
        "model": clf, "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc, "cv_f1": cv_sc,
        "train_time": round(elapsed, 2),
        "y_pred": y_pred, "y_proba": y_proba,
        "cm": confusion_matrix(y_test, y_pred).tolist()
    }
    ann_tag = " <- ANN" if "ANN" in name else ""
    print(f"{name:<22} {acc:>6.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {auc:>6.3f}  {elapsed:>5.1f}s{ann_tag}")

print("-" * 70)

# 6. Select Best
best_name = max(results, key=lambda k: results[k]["f1"])
best      = results[best_name]
print(f"\nBest Model: {best_name}  (F1={best['f1']:.3f})")

# 7. ANN Summary
ann = results["ANN (Deep Learning)"]["model"]
print("\n-- ANN Architecture -------------------------------------------------")
print(f"  Input  layer : {len(available)} neurons (one per feature)")
print(f"  Hidden layer1: 128 neurons  ReLU")
print(f"  Hidden layer2:  64 neurons  ReLU")
print(f"  Hidden layer3:  32 neurons  ReLU")
print(f"  Output layer :   2 neurons  Softmax (Real / Fake)")
print(f"  Optimizer: Adam  |  L2 reg alpha=0.001  |  Early stopping: Yes")
print(f"  Epochs run: {ann.n_iter_}   Accuracy: {results['ANN (Deep Learning)']['accuracy']:.3f}   F1: {results['ANN (Deep Learning)']['f1']:.3f}")

# 8. Save Artifacts
pickle.dump(best["model"], open("model.pkl", "wb"))
pickle.dump(scaler,         open("scaler.pkl", "wb"))
pickle.dump(available,      open("feature_cols.pkl", "wb"))
pickle.dump(results["ANN (Deep Learning)"]["model"], open("ann_model.pkl", "wb"))
metrics_summary = {
    name: {k: v for k, v in r.items() if k not in ("model","y_pred","y_proba")}
    for name, r in results.items()
}
with open("metrics.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)
print("\nSaved: model.pkl, scaler.pkl, feature_cols.pkl, ann_model.pkl, metrics.json")

# 9. Plots
import os
os.makedirs("static/plots", exist_ok=True)
DARK = '#0d1117'
names = list(results.keys())

# Accuracy + F1 grouped bar
fig, ax = plt.subplots(figsize=(11, 5))
fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
x = np.arange(len(names)); w = 0.35
acc_vals = [results[n]["accuracy"] for n in names]
f1_vals  = [results[n]["f1"]       for n in names]
b1 = ax.bar(x - w/2, acc_vals, w, color='#0088cc', label='Accuracy', edgecolor='none')
b2 = ax.bar(x + w/2, f1_vals,  w, color='#f5a623', label='F1 Score',  edgecolor='none')
ann_idx = names.index("ANN (Deep Learning)")
b1[ann_idx].set_color('#00d4ff'); b2[ann_idx].set_color('#ff6b9d')
ax.set_ylim(0.7, 1.04)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha='right', color='#8899aa', fontsize=9)
ax.set_ylabel("Score", color='#e0e6ed', fontsize=11)
ax.set_title("Algorithm Comparison: Accuracy vs F1 Score  (ANN highlighted in cyan/pink)",
             color='#e0e6ed', fontsize=12, fontweight='bold')
ax.tick_params(colors='#8899aa')
for sp in ax.spines.values(): sp.set_color('#2a3a4a')
ax.legend(facecolor=DARK, labelcolor='#e0e6ed', fontsize=9)
for bar, val in zip(list(b1)+list(b2), acc_vals+f1_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f'{val:.3f}', ha='center', va='bottom', color='white', fontsize=7.5)
plt.tight_layout()
plt.savefig("static/plots/accuracy_comparison.png", dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False, linewidths=0.5,
            xticklabels=['Real','Fake'], yticklabels=['Real','Fake'])
ax.set_title(f"Confusion Matrix — {best_name}", color='#e0e6ed', fontsize=12)
ax.tick_params(colors='#e0e6ed')
plt.tight_layout()
plt.savefig("static/plots/confusion_matrix.png", dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()

# ANN loss curve
fig, ax = plt.subplots(figsize=(7, 4))
fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
ax.plot(ann.loss_curve_, color='#00d4ff', linewidth=2.5, label='Training Loss')
if hasattr(ann, 'validation_scores_') and ann.validation_scores_:
    val_loss = [1 - s for s in ann.validation_scores_]
    ax.plot(val_loss, color='#ff6b9d', linewidth=2, linestyle='--', label='Validation Loss')
ax.set_xlabel("Epoch", color='#8899aa', fontsize=10)
ax.set_ylabel("Loss", color='#8899aa', fontsize=10)
ax.set_title("ANN Training Loss Curve  (Input 10 -> 128 -> 64 -> 32 -> Output 2)",
             color='#e0e6ed', fontsize=12, fontweight='bold')
ax.tick_params(colors='#8899aa')
for sp in ax.spines.values(): sp.set_color('#2a3a4a')
ax.legend(facecolor=DARK, labelcolor='#e0e6ed', fontsize=9)
ax.grid(color='#1a2d40', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("static/plots/ann_loss_curve.png", dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()

# Training time chart
fig, ax = plt.subplots(figsize=(9, 4))
fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
times  = [results[n]["train_time"] for n in names]
colors = ['#00d4ff' if "ANN" in n else '#1a4a6a' for n in names]
bars   = ax.bar(names, times, color=colors, edgecolor='none', width=0.55)
ax.set_ylabel("Training Time (s)", color='#e0e6ed', fontsize=11)
ax.set_title("Training Time by Algorithm", color='#e0e6ed', fontsize=12, fontweight='bold')
ax.tick_params(colors='#8899aa')
for sp in ax.spines.values(): sp.set_color('#2a3a4a')
for bar, val in zip(bars, times):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f'{val:.1f}s', ha='center', va='bottom', color='white', fontsize=9)
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.savefig("static/plots/training_time.png", dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()

print("Plots saved: accuracy_comparison | confusion_matrix | ann_loss_curve | training_time")
print("\nTraining complete!")
