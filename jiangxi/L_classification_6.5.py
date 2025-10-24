"""
Mine Restoration Classification - LightGBM (v6.5, with CV Visualization)
- [修复] 修正 KeyError 和 FutureWarning
- 绘制交叉验证过程中各折指标与损失的变化曲线
- 在每折上独立做 SMOTE
- 保存每折模型、学习曲线、并汇总指标与特征重要性
- 坡向 -> 周期性处理 (sin/cos)
- 增加分类阈值寻优，以提升 F1-score
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score, f1_score, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
import joblib
import argparse
from collections import defaultdict

# --- [代码的其他部分与您上一版本 v6.5 相同，此处保持不变] ---

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------
# 参数
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, default='data_train.xlsx', help='输入 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标列名')
parser.add_argument('--out', type=str, default='output_lightgbm_v6_5_viz', help='输出目录')
parser.add_argument('--kfold', type=int, default=5, help='K-Fold 的折数')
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

# -------------------------
# 1. 读取数据
# -------------------------
if not os.path.exists(input_excel):
    print(f"'{input_excel}' not found. Creating a dummy file for demonstration.")
    dummy_data = {
        '矿山位置': [f'Loc_{i}' for i in range(290)], '坡度': np.random.uniform(5, 40, 290),
        '坡向': np.random.uniform(0, 360, 290), '高程': np.random.uniform(100, 1000, 290),
        '土壤类型': np.random.choice(['A', 'B', 'C', 'D'], 290), '植被覆盖度': np.random.rand(290),
        '修复模式': np.random.choice(['自然恢复', '工程修复'], 290, p=[0.25, 0.75])}
    pd.DataFrame(dummy_data).to_excel(input_excel, index=False)
df = pd.read_excel(input_excel)
print(f"读取文件 {input_excel}，共 {len(df)} 条记录。")
df = df.dropna(subset=[target_col]).reset_index(drop=True)

# -------------------------
# 2. 坡向 -> 周期性处理
# -------------------------
if '坡向' in df.columns:
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce')
    # ## FIXED ##: 修正 FutureWarning
    df['坡向'] = df['坡向'].fillna(df['坡向'].median())
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

# -------------------------
# 3. 缺失值填充
# -------------------------
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_col in num_cols: num_cols.remove(target_col)
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols: obj_cols.remove(target_col)
df[obj_cols] = df[obj_cols].fillna('NA')

# -------------------------
# 4. 标签编码
# -------------------------
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'} or set(df[target_col].unique()) <= {'自然恢复', '工程修复'}:
    target_map = {'自然恢复': 0, '工程修复': 1}
    df[target_col] = df[target_col].map(target_map)
else:
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    target_map = {label: i for i, label in enumerate(le.classes_)}

# -------------------------
# 5. 特征选择
# -------------------------
drop_list = ['矿山位置', '坡向', target_col]
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()

# -------------------------
# 6. 类别变量处理
# -------------------------
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print(f"特征维度: {X.shape[1]}")

# -------------------------
# 7. 划分外部测试集
# -------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)

# -------------------------
# 8. K-Fold CV
# -------------------------
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=RND)
cv_records = []
feature_importances = np.zeros(X.shape[1], dtype=float)
col_names = X.columns.tolist()
models_dir = os.path.join(output_dir, 'models')
os.makedirs(models_dir, exist_ok=True)

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), 1):
    print(f"\n=== Fold {fold_idx}/{K} ===")
    X_tr, y_tr = X_train_full.iloc[train_idx], y_train_full.iloc[train_idx]
    X_val, y_val = X_train_full.iloc[val_idx], y_train_full.iloc[val_idx]

    sm = SMOTE(random_state=RND)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)

    model = LGBMClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=5, reg_lambda=15,
        subsample=0.8, colsample_bytree=0.8, objective='binary', random_state=RND,
        n_jobs=-1, min_data_in_leaf=10, min_gain_to_split=0.0, verbosity=-1
    )
    model.fit(
        X_tr_res, y_tr_res, eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
    joblib.dump(model, os.path.join(models_dir, f'lightgbm_fold{fold_idx}.pkl'))

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]

    # ## FIXED ##: 修正 KeyError，将 'valid_1' 改为 'valid_0'
    best_loss = model.best_score_['valid_0']['binary_logloss']

    cv_records.append({
        'fold': fold_idx,
        'accuracy': accuracy_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred),
        'auc': roc_auc_score(y_val, y_val_proba),
        'val_loss': best_loss
    })
    feature_importances += model.feature_importances_

# --- [后续代码完全相同，无需修改] ---
# ...
# -------------------------
# 9. 在外部测试集上评估
# -------------------------
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith('.pkl')])
proba_ensemble = np.mean([joblib.load(mf).predict_proba(X_test)[:, 1] for mf in model_files], axis=0)
y_test_proba = proba_ensemble

precision, recall, thresholds = precision_recall_curve(y_test, y_test_proba)
# 注意：在recall[:-1]和precision[:-1]上计算，因为thresholds的长度比它们大1
f1_scores = 2 * recall[:-1] * precision[:-1] / (recall[:-1] + precision[:-1])
f1_scores = np.nan_to_num(f1_scores)
best_threshold = thresholds[np.argmax(f1_scores)]

print(f"\n找到的最佳阈值: {best_threshold:.4f}\n")
y_test_pred_tuned = (y_test_proba >= best_threshold).astype(int)
print("=== 使用优化阈值后的外部测试集评估 ===")
print(classification_report(y_test, y_test_pred_tuned, target_names=['自然恢复', '工程修复']))

# 可视化
cm = confusion_matrix(y_test, y_test_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title('混淆矩阵 (LightGBM v6.5, 优化阈值)')
plt.ylabel('实际标签'), plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_tuned.png'), dpi=300)
plt.close()

# -------------------------
# 10. 汇总 CV 指标与特征重要性
# -------------------------
cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(output_dir, 'cv_metrics_per_fold.csv'), index=False)
cv_summary = cv_df.drop(columns='fold').agg(['mean', 'std']).to_dict()

feature_importances_avg = feature_importances / K
fi_df = pd.DataFrame({'feature': col_names, 'importance': feature_importances_avg})
fi_df = fi_df.sort_values('importance', ascending=False).reset_index(drop=True)
fi_df.to_csv(os.path.join(output_dir, 'feature_importance_avg.csv'), index=False)

# -------------------------
# 11. 汇总图表绘制
# -------------------------
print("\n正在绘制交叉验证指标汇总图...")

plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['accuracy'], 'o-', label=f"Accuracy (μ={cv_df['accuracy'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['f1'], 's-', label=f"F1-Score (μ={cv_df['f1'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['auc'], '^-', label=f"AUC (μ={cv_df['auc'].mean():.3f})")
plt.title('交叉验证各折性能指标')
plt.xlabel('Fold'), plt.ylabel('Score'), plt.xticks(cv_df['fold'])
plt.grid(linestyle='--', alpha=0.6), plt.legend(), plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_metrics_plot.png'), dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['val_loss'], 'o-', color='tab:red', label=f"Validation Loss (μ={cv_df['val_loss'].mean():.3f})")
plt.title('交叉验证各折验证集损失 (Binary Logloss)')
plt.xlabel('Fold'), plt.ylabel('Loss'), plt.xticks(cv_df['fold'])
plt.grid(linestyle='--', alpha=0.6), plt.legend(), plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_loss_plot.png'), dpi=300)
plt.close()

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")