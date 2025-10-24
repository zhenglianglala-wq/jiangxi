# -*- coding: utf-8 -*-
"""
Mine Restoration Classification - LightGBM (v2.0 - For Augmented Real Data)

版本说明:
此版本专为增加了真实“自然恢复”样本后的新数据集设计。
1. 移除所有人工数据生成方法 (SMOTE)，因为真实数据的增加使其不再必要。
2. 核心任务是重新评估类别权重。请务必根据新的数据比例调整 class_weight。
3. 保留了所有有效的改进：特征工程、正则化参数、高beta阈值优化。
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from lightgbm import LGBMClassifier, early_stopping
import joblib
import argparse
import lightgbm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------- 参数 -------------------------
parser = argparse.ArgumentParser(description="LightGBM分类模型训练脚本 (v2.0 New Data)")
parser.add_argument('--input', type=str, default='train_all_points.xlsx', help='输入包含新数据的 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标变量列名')
parser.add_argument('--out', type=str, default='output_lightgbm_2.0_new_data', help='输出目录')
parser.add_argument('--kfold', type=int, default=5, help='交叉验证折数')
parser.add_argument('--random-state', type=int, default=42, help='随机种子')
try:
    args = parser.parse_args()
except SystemExit:
    args = parser.parse_args([])

input_excel = args.input
target_col = args.target
output_dir = args.out
K = args.kfold
RND = args.random_state
os.makedirs(output_dir, exist_ok=True)

# ------------------------- 1. 数据读取 -------------------------
if not os.path.exists(input_excel):
    print(f"错误: 找不到输入文件 {input_excel}")
    print("请确保将 '--input' 参数设置为您合并了新数据的Excel文件名。")
    sys.exit(1)

df = pd.read_excel(input_excel)
df = df.dropna(subset=[target_col]).reset_index(drop=True)
print(f"✅ 成功读取文件 '{input_excel}'，共 {len(df)} 条记录。")

# ------------------------- 2. 标签编码与数据检查 -------------------------
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'}:
    target_map = {'自然恢复': 0, '工程修复': 1}
    df[target_col] = df[target_col].map(target_map)
else:
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    target_map = {label: i for i, label in enumerate(le.classes_)}
print("目标映射关系:", target_map)

# --- 关键步骤：检查新的类别分布 ---
print("\n" + "="*20)
print("请检查新的数据类别分布：")
print(df[target_col].value_counts())
print("="*20 + "\n")


# ------------------------- 3. 预处理（与之前保持一致） -------------------------
if '坡向' in df.columns:
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce').fillna(df['坡向'].median())
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

num_cols_original = df.select_dtypes(include=np.number).columns.tolist()
if target_col in num_cols_original: num_cols_original.remove(target_col)
if '坡向' in num_cols_original: num_cols_original.remove('坡向')
df[num_cols_original] = df[num_cols_original].fillna(df[num_cols_original].median())

obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols: obj_cols.remove(target_col)
df[obj_cols] = df[obj_cols].fillna('NA')

print("自动生成平方项和交互特征...")
for col in num_cols_original:
    df[f"{col}_sq"] = df[col] ** 2
if "坡度" in df.columns and "NDVI" in df.columns:
    df["坡度xNDVI"] = df["坡度"] * df["NDVI"]

drop_list = ['坡向', target_col]
X = df.drop(columns=[c for c in drop_list if c in df.columns]).copy()
y = df[target_col].copy()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
X = pd.get_dummies(X, columns=[c for c in cat_cols if c in X.columns], drop_first=True)
print(f"预处理后特征维度: {X.shape[1]}")

scaler = StandardScaler()
X[X.columns] = scaler.fit_transform(X[X.columns])

# ------------------------- 4. 划分外部测试集 -------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)

# ------------------------- 5. 模型与交叉验证 -------------------------
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=RND)
cv_records, feature_importances = [], np.zeros(X.shape[1], dtype=float)
models_dir = os.path.join(output_dir, "models")
os.makedirs(models_dir, exist_ok=True)

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), 1):
    print(f"\n=== Fold {fold_idx}/{K} ===")
    # --- 核心变化：不再使用SMOTE，直接使用原始训练数据 ---
    X_tr, y_tr = X_train_full.iloc[train_idx], y_train_full.iloc[train_idx]
    X_val, y_val = X_train_full.iloc[val_idx], y_train_full.iloc[val_idx]

    model = LGBMClassifier(
        n_estimators=4000,
        learning_rate=0.01,
        num_leaves=21,
        max_depth=6,
        min_child_samples=30,
        reg_alpha=5,
        reg_lambda=15,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        random_state=RND,
        n_jobs=-1,
        verbosity=-1,

        # --- 关键步骤：请根据上面的类别分布检查结果，调整或移除以下参数 ---
        # 示例1: 如果数据接近平衡 (如 1.5:1 或更低)，请删除或注释掉这两行。
        # 示例2: 如果仍是 2:1 的不平衡，可尝试 class_weight={0: 2, 1: 1}，并移除 scale_pos_weight。
        # 示例3: 如果仍是 3:1 的不平衡，可尝试 class_weight={0: 3, 1: 1}。
        class_weight={0: 2, 1: 1},  # <--- TODO: 在此调整或删除！
        # scale_pos_weight=1.5,     # <--- TODO: 通常在设置class_weight后不再需要，建议删除。
    )

    model.fit(
        X_tr, y_tr, # 直接使用原始数据
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100, verbose=True)]
    )
    
    # ... 后续代码（评估、保存等）保持不变 ...
    joblib.dump(model, os.path.join(models_dir, f"lightgbm_fold{fold_idx}.pkl"))
    y_val_proba = model.predict_proba(X_val)[:, 1]
    best_loss = model.best_score_["valid_0"]["binary_logloss"]
    cv_records.append({"fold": fold_idx, "auc": roc_auc_score(y_val, y_val_proba), "val_loss": best_loss})


# ------------------------- 6. 阈值优化与评估 -------------------------
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith(".pkl")])
proba_ensemble = np.mean([joblib.load(m).predict_proba(X_test)[:, 1] for m in model_files], axis=0)

precision, recall, thresholds = precision_recall_curve(y_test, proba_ensemble)
beta = 3
f_beta_numerator = (1 + beta**2) * precision * recall
f_beta_denominator = (beta**2 * precision) + recall
f_beta = np.divide(f_beta_numerator, f_beta_denominator, out=np.zeros_like(f_beta_denominator), where=f_beta_denominator!=0)
best_threshold = thresholds[np.argmax(f_beta[:-1])]

print(f"\n找到的最佳分类阈值 (β-F1, β={beta}): {best_threshold:.4f}")
y_test_pred_tuned = (proba_ensemble >= best_threshold).astype(int)

print("\n=== 使用优化阈值后的外部测试集评估报告 ===")
print(classification_report(y_test, y_test_pred_tuned, target_names=["自然恢复", "工程修复"]))

# ... 后续代码（保存图表和Excel文件）保持不变 ...
cm = confusion_matrix(y_test, y_test_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["自然恢复", "工程修复"], yticklabels=["自然恢复", "工程修复"])
plt.title(f"混淆矩阵 (优化阈值: {best_threshold:.2f})")
plt.ylabel("实际标签"); plt.xlabel("预测标签")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix_tuned.png"), dpi=300)
plt.close()

cv_df = pd.DataFrame(cv_records)
cv_summary = cv_df.drop(columns="fold").agg(["mean", "std"]).round(4)
print("\n=== 交叉验证性能汇总 ===")
print(cv_summary)
cv_df.to_excel(os.path.join(output_dir, "cv_metrics_per_fold.xlsx"), index=False)

feature_importances_avg = feature_importances / K
fi_df = pd.DataFrame({"feature": X.columns, "importance": feature_importances_avg}).sort_values("importance", ascending=False)
fi_df.to_excel(os.path.join(output_dir, "feature_importance_avg.xlsx"), index=False)

plt.figure(figsize=(10, 8))
sns.barplot(x="importance", y="feature", data=fi_df.head(20), orient="h")
plt.title("平均特征重要性 (Top 20)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_importance_avg.png"), dpi=300)
plt.close()

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")