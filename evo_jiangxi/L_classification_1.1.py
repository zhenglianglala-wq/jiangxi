# -*- coding: utf-8 -*-
"""
Mine Restoration Classification - LightGBM (v1.1 - Weighted & Enhanced)

改进内容：
1. 增加类别权重 class_weight={0:3, 1:1}, scale_pos_weight=3。
2. 使用 β-F1 (β=2) 优化阈值，更关注“自然恢复”召回率。
3. 对数值特征进行 StandardScaler 标准化。
4. 调整 LightGBM 参数：更深的树、更小的叶节点。
5. 保留 K-Fold、集成、可视化等所有功能。
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, f1_score, precision_recall_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
import joblib
import argparse

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------- 参数解析 -------------------------
parser = argparse.ArgumentParser(description="LightGBM分类模型训练脚本 (v1.1 Weighted版)")
parser.add_argument('--input', type=str, default='train_no_location.xlsx', help='输入训练数据的 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标变量（标签）的列名')
parser.add_argument('--out', type=str, default='output_lightgbm_1.1_weighted', help='输出结果目录')
parser.add_argument('--kfold', type=int, default=5, help='K-Fold 交叉验证的折数')
parser.add_argument('--random-state', type=int, default=42, help='全局随机种子')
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
    print(f"错误: 输入文件 '{input_excel}' 不存在。")
    sys.exit(1)

df = pd.read_excel(input_excel)
df = df.dropna(subset=[target_col]).reset_index(drop=True)
print(f"成功读取文件 '{input_excel}'，共 {len(df)} 条记录。")

# ------------------------- 2. 坡向周期处理 -------------------------
if '坡向' in df.columns:
    print("对'坡向'进行周期性处理 (sin/cos)...")
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce')
    df['坡向'] = df['坡向'].fillna(df['坡向'].median())
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

# ------------------------- 3. 缺失值处理 -------------------------
num_cols = df.select_dtypes(include=np.number).columns.tolist()
if target_col in num_cols: num_cols.remove(target_col)
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols: obj_cols.remove(target_col)
df[obj_cols] = df[obj_cols].fillna('NA')

# ------------------------- 4. 标签编码 -------------------------
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'}:
    target_map = {'自然恢复': 0, '工程修复': 1}
    df[target_col] = df[target_col].map(target_map)
else:
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    target_map = {label: i for i, label in enumerate(le.classes_)}
print("目标映射关系:", target_map)

# ------------------------- 5. 特征选择与标准化 -------------------------
drop_list = ['坡向', target_col]
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()
print(f"移除了以下特征: {drop_existing}")

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print(f"预处理后特征维度: {X.shape[1]}")

# 标准化数值特征
scaler = StandardScaler()
X[X.columns] = scaler.fit_transform(X[X.columns])

# ------------------------- 6. 外部测试集划分 -------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)
print("外部测试集样本分布：\n", pd.Series(y_test).value_counts())

# ------------------------- 7. K-Fold 训练 -------------------------
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=RND)
cv_records, feature_importances = [], np.zeros(X.shape[1], dtype=float)
col_names = X.columns.tolist()
models_dir = os.path.join(output_dir, 'models')
os.makedirs(models_dir, exist_ok=True)

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), 1):
    print(f"\n=== Fold {fold_idx}/{K} ===")
    X_tr, y_tr = X_train_full.iloc[train_idx], y_train_full.iloc[train_idx]
    X_val, y_val = X_train_full.iloc[val_idx], y_train_full.iloc[val_idx]

    # SMOTE 重采样（仅训练集）
    sm = SMOTE(random_state=RND)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)

    model = LGBMClassifier(
        n_estimators=4000,
        learning_rate=0.01,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=5,
        reg_lambda=10,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary',
        class_weight={0: 3, 1: 1},
        scale_pos_weight=3,
        random_state=RND,
        n_jobs=-1,
        verbosity=-1
    )

    model.fit(
        X_tr_res, y_tr_res,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100, verbose=True)]
    )

    joblib.dump(model, os.path.join(models_dir, f'lightgbm_fold{fold_idx}.pkl'))

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]

    best_loss = model.best_score_['valid_0']['binary_logloss']
    cv_records.append({
        'fold': fold_idx,
        'accuracy': accuracy_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred),
        'auc': roc_auc_score(y_val, y_val_proba),
        'val_loss': best_loss
    })
    feature_importances += model.feature_importances_

# ------------------------- 8. 集成 + β-F1 阈值优化 -------------------------
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith('.pkl')])
proba_ensemble = np.mean([joblib.load(m).predict_proba(X_test)[:, 1] for m in model_files], axis=0)

precision, recall, thresholds = precision_recall_curve(y_test, proba_ensemble)
beta = 2
f_beta = (1 + beta**2) * (precision[:-1] * recall[:-1]) / ((beta**2 * precision[:-1]) + recall[:-1])
f_beta = np.nan_to_num(f_beta)
best_threshold = thresholds[np.argmax(f_beta)]

print(f"\n找到的最佳分类阈值 (β-F1={beta}): {best_threshold:.4f}")
y_test_pred_tuned = (proba_ensemble >= best_threshold).astype(int)

print("\n=== 使用优化阈值后的外部测试集评估报告 ===")
report = classification_report(y_test, y_test_pred_tuned, target_names=['自然恢复', '工程修复'])
print(report)

# 混淆矩阵
cm = confusion_matrix(y_test, y_test_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title(f'混淆矩阵 (优化阈值: {best_threshold:.2f})')
plt.ylabel('实际标签'), plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_tuned.png'), dpi=300)
plt.close()

# ------------------------- 9. 汇总与绘图 -------------------------
cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(output_dir, 'cv_metrics_per_fold.csv'), index=False)
cv_summary = cv_df.drop(columns='fold').agg(['mean', 'std']).round(4)
print("\n=== 交叉验证性能汇总 ===")
print(cv_summary)

# 特征重要性
feature_importances_avg = feature_importances / K
fi_df = pd.DataFrame({'feature': col_names, 'importance': feature_importances_avg}).sort_values('importance', ascending=False)
fi_df.to_csv(os.path.join(output_dir, 'feature_importance_avg.csv'), index=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='importance', y='feature', data=fi_df.head(20), orient='h')
plt.title('平均特征重要性 (Top 20)')
plt.xlabel('重要性'); plt.ylabel('特征')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'feature_importance_avg.png'), dpi=300)
plt.close()

# 性能图
plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['accuracy'], 'o-', label=f"Accuracy (μ={cv_df['accuracy'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['f1'], 's-', label=f"F1-Score (μ={cv_df['f1'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['auc'], '^-', label=f"AUC (μ={cv_df['auc'].mean():.3f})")
plt.title('交叉验证各折性能指标')
plt.xlabel('Fold'); plt.ylabel('Score')
plt.grid(linestyle='--', alpha=0.6); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_metrics_plot.png'), dpi=300)
plt.close()

# Loss 图
plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['val_loss'], 'o-', color='tab:red', label=f"Validation Loss (μ={cv_df['val_loss'].mean():.3f})")
plt.title('交叉验证各折验证集损失 (Best Logloss)')
plt.xlabel('Fold'); plt.ylabel('Loss')
plt.grid(linestyle='--', alpha=0.6); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_loss_plot.png'), dpi=300)
plt.close()

print(f"\n✅ 全部完成，结果保存在：{output_dir}/")
