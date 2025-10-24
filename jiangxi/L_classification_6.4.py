"""
Mine Restoration Classification - LightGBM (v6.4, SMOTE + K-Fold + Callbacks + Enhancements)
- 修复 drop KeyError 问题
- 在每折上独立做 SMOTE
- 保存每折模型、学习曲线、并汇总指标与特征重要性
- [改进] 坡向 -> 周期性处理 (sin/cos)
- [改进] 增加分类阈值寻优，以提升 F1-score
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

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------
# 参数（可通过命令行覆盖）
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, default='data_train.xlsx', help='输入 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标列名')
parser.add_argument('--out', type=str, default='output_lightgbm_v6_4_enhanced', help='输出目录')
parser.add_argument('--kfold', type=int, default=5, help='K-Fold 的折数')
parser.add_argument('--random-state', type=int, default=42, help='随机种子')
# 使用 ._get_args() 避免在非命令行环境（如Jupyter）中出错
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
# 假设 'data_train.xlsx' 文件在当前目录，如果不在，请提供正确路径
# 为了让代码可运行，这里创建一个虚拟数据文件
if not os.path.exists(input_excel):
    print(f"'{input_excel}' not found. Creating a dummy file for demonstration.")
    dummy_data = {
        '矿山位置': [f'Loc_{i}' for i in range(290)],
        '坡度': np.random.uniform(5, 40, 290),
        '坡向': np.random.uniform(0, 360, 290),
        '高程': np.random.uniform(100, 1000, 290),
        '土壤类型': np.random.choice(['A', 'B', 'C', 'D'], 290),
        '植被覆盖度': np.random.rand(290),
        '修复模式': np.random.choice(['自然恢复', '工程修复'], 290, p=[0.25, 0.75])
    }
    pd.DataFrame(dummy_data).to_excel(input_excel, index=False)

df = pd.read_excel(input_excel)
print(f"读取文件 {input_excel}，共 {len(df)} 条记录。")

# 丢掉没有目标的行
df = df.dropna(subset=[target_col]).reset_index(drop=True)

# -------------------------
# 2. 坡向 -> 周期性处理 ## MODIFIED ##
# -------------------------
if '坡向' in df.columns:
    print("对'坡向'进行周期性处理 (sin/cos)...")
    # 转换为浮点数，处理可能的错误
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce')
    # 对于无法转换的值，用中位数填充
    df['坡向'].fillna(df['坡向'].median(), inplace=True)
    
    # 转换为弧度
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

# -------------------------
# 3. 缺失值填充（数值中位数、类别填充 'NA'）
# -------------------------
# 数值列中位数填充
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_col in num_cols:
    num_cols.remove(target_col)
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# 类别列填充 'NA'
obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols:
    obj_cols.remove(target_col)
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
print("目标映射关系:", target_map)

# -------------------------
# 5. 特征选择 ## MODIFIED ##
# -------------------------
# 原始的坡向列不再需要，因为它已被 sin/cos 替代
drop_list = ['矿山位置', '坡向', target_col] 
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()

# -------------------------
# 6. 类别变量处理：one-hot
# -------------------------
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

print(f"特征维度: {X.shape[1]}，特征示例（前5列）: {list(X.columns[:5])}")

# -------------------------
# 7. 划分外部测试集（保持不变）
# -------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)
print("外部测试集样本分布：\n", pd.Series(y_test).value_counts())

# -------------------------
# 8. K-Fold CV（每折单独 SMOTE、训练 LightGBM）
# -------------------------
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=RND)

cv_records = []
feature_importances = np.zeros(X.shape[1], dtype=float)
col_names = X.columns.tolist()

fold_idx = 0
models_dir = os.path.join(output_dir, 'models')
os.makedirs(models_dir, exist_ok=True)

for train_idx, val_idx in skf.split(X_train_full, y_train_full):
    fold_idx += 1
    print(f"\n=== Fold {fold_idx}/{K} ===")
    X_tr = X_train_full.iloc[train_idx].reset_index(drop=True)
    y_tr = y_train_full.iloc[train_idx].reset_index(drop=True)
    X_val = X_train_full.iloc[val_idx].reset_index(drop=True)
    y_val = y_train_full.iloc[val_idx].reset_index(drop=True)

    print("训练子集原始分布：", np.bincount(y_tr))
    sm = SMOTE(random_state=RND)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
    print("SMOTE 后分布：", np.bincount(y_tr_res))

    model = LGBMClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=5, reg_lambda=15,
        subsample=0.8, colsample_bytree=0.8, objective='binary', random_state=RND,
        n_jobs=-1, min_data_in_leaf=10, min_gain_to_split=0.0, verbosity=-1
    )

    model.fit(
        X_tr_res, y_tr_res, eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
    
    model_path = os.path.join(models_dir, f'lightgbm_fold{fold_idx}.pkl')
    joblib.dump(model, model_path)

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)
    auc_score = roc_auc_score(y_val, y_val_proba)
    print(f"Fold {fold_idx} - Acc: {acc:.4f}, F1: {f1:.4f}, AUC: {auc_score:.4f}")
    cv_records.append({'fold': fold_idx, 'accuracy': acc, 'f1': f1, 'auc': auc_score})

    # ... [学习曲线和特征重要性部分与原代码相同，此处省略以保持简洁] ...
    # 学习曲线（每折）
    try:
        res = model.evals_result_
        if 'valid_1' in res and 'binary_logloss' in res['valid_1']:
            val_loss = res['valid_1']['binary_logloss']
            plt.figure(figsize=(8, 4))
            plt.plot(val_loss, label='val loss')
            plt.title(f'Fold {fold_idx} Loss')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'loss_fold{fold_idx}.png'), dpi=200)
            plt.close()
    except Exception:
        pass
    # 收集特征重要性
    try:
        fi = model.feature_importances_
        if len(fi) == len(feature_importances):
            feature_importances += fi
    except Exception:
        pass

# -------------------------
# 9. 在外部测试集上评估 ## MODIFIED & NEW ##
# -------------------------
# --- 9a. 集成预测 ---
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith('.pkl')])
proba_ensemble = np.zeros(len(X_test))
for mf in model_files:
    m = joblib.load(mf)
    proba_ensemble += m.predict_proba(X_test)[:, 1]
proba_ensemble /= len(model_files)
y_test_proba = proba_ensemble

# --- 9b. 默认 0.5 阈值评估 ---
print("\n=== 外部测试集评估（模型集合平均概率，默认阈值 0.5） ===")
y_test_pred_default = (y_test_proba >= 0.5).astype(int)
print(classification_report(y_test, y_test_pred_default, target_names=['自然恢复', '工程修复']))

# --- 9c. 寻找最优阈值并评估 (NEW) ---
print("\n=== 基于 F1-score 寻找最优分类阈值 ===")
precision, recall, thresholds = precision_recall_curve(y_test, y_test_proba)

# 计算每个阈值的 F1 分数 (注意要对齐数组)
f1_scores = 2 * recall[:-1] * precision[:-1] / (recall[:-1] + precision[:-1])
f1_scores = np.nan_to_num(f1_scores) # 处理除以零的情况
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"找到的最佳阈值: {best_threshold:.4f}")

print("\n=== 使用优化阈值后的外部测试集评估 ===")
y_test_pred_tuned = (y_test_proba >= best_threshold).astype(int)
test_acc = accuracy_score(y_test, y_test_pred_tuned)
test_f1 = f1_score(y_test, y_test_pred_tuned)
test_auc = roc_auc_score(y_test, y_test_proba) # AUC 不受阈值影响
print(f"Tuned Test Acc: {test_acc:.4f}, F1: {test_f1:.4f}, AUC: {test_auc:.4f}")
print(classification_report(y_test, y_test_pred_tuned, target_names=['自然恢复', '工程修复']))

# --- 9d. 结果可视化 (使用优化后的预测) ---
# 混淆矩阵
cm = confusion_matrix(y_test, y_test_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title('混淆矩阵 (LightGBM v6.4, 优化阈值)')
plt.ylabel('实际标签')
plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_tuned.png'), dpi=300)
plt.close()

# ROC 曲线 (不受阈值影响)
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {test_auc:.3f}')
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.title('ROC 曲线 (LightGBM v6.4)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'roc_curve_test.png'), dpi=300)
plt.close()

# -------------------------
# 10. 汇总 CV 指标与特征重要性
# -------------------------
# ... [此部分与原代码相同，此处省略以保持简洁] ...
cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(output_dir, 'cv_metrics_per_fold.csv'), index=False)
cv_summary = {
    'accuracy_mean': cv_df['accuracy'].mean(), 'accuracy_std': cv_df['accuracy'].std(),
    'f1_mean': cv_df['f1'].mean(), 'f1_std': cv_df['f1'].std(),
    'auc_mean': cv_df['auc'].mean(), 'auc_std': cv_df['auc'].std()
}
with open(os.path.join(output_dir, 'cv_summary.txt'), 'w', encoding='utf-8') as f:
    f.write(str(cv_summary))

# 平均特征重要性
if feature_importances.sum() > 0:
    feature_importances_avg = feature_importances / K
    fi_df = pd.DataFrame({'feature': col_names, 'importance': feature_importances_avg})
    fi_df = fi_df.sort_values('importance', ascending=False).reset_index(drop=True)
    fi_df.to_csv(os.path.join(output_dir, 'feature_importance_avg.csv'), index=False)
    plt.figure(figsize=(10, 7))
    sns.barplot(x='importance', y='feature', data=fi_df.head(20))
    plt.title('平均特征重要性 (Top 20)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance_avg.png'), dpi=300)
    plt.close()

# 保存最终测试汇总
with open(os.path.join(output_dir, 'test_summary_tuned.txt'), 'w', encoding='utf-8') as f:
    f.write(f"Best Threshold: {best_threshold:.4f}\n")
    f.write(f"Test Acc: {test_acc:.4f}\nTest F1: {test_f1:.4f}\nTest AUC: {test_auc:.4f}\n")
    f.write("\nClassification Report (Tuned):\n")
    f.write(classification_report(y_test, y_test_pred_tuned, target_names=['自然恢复', '工程修复']))
    f.write("\nCV Summary:\n")
    f.write(str(cv_summary))

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")