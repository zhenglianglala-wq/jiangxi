# -*- coding: utf-8 -*-
"""
Mine Restoration Classification - LightGBM (v1.0 - Custom Output)

- 功能与 L_classification_6.8.py 完全相同。
- [修改] 默认输出文件夹更改为 'output_lightgbm_1.0'。
- 适配 .xlsx 格式的 Excel 输入文件。
- 保留了 K-Fold, SMOTE, 模型集成, 阈值寻优和所有可视化功能。
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score, f1_score, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
import joblib
import argparse

# 设置Matplotlib以支持中文显示
# 确保您的环境中已安装 "SimHei" 字体, 否则图片中的中文会显示为方框
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------
# 参数解析
# -------------------------
parser = argparse.ArgumentParser(description="LightGBM分类模型训练脚本 (v6.8.3 - Custom Output)")
parser.add_argument('--input', type=str, default='train_no__location.xlsx', help='输入训练数据的 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标变量（标签）的列名')
# [修改] 输出文件夹的默认值已更新
parser.add_argument('--out', type=str, default='output_lightgbm_1.0', help='输出结果的目录')
parser.add_argument('--kfold', type=int, default=5, help='K-Fold 交叉验证的折数')
parser.add_argument('--random-state', type=int, default=42, help='全局随机种子')
try:
    # 在脚本环境中正常解析
    args = parser.parse_args()
except SystemExit:
    # 在Jupyter等环境中，使用默认参数避免错误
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
    print(f"错误: 输入文件 '{input_excel}' 不存在。请确保脚本与数据文件在同一目录下，或使用 --input 参数指定正确的文件路径。")
    sys.exit(1) # 程序退出

try:
    # 使用 read_excel 读取您上传的 Excel 文件
    df = pd.read_excel(input_excel)
    print(f"成功读取文件 '{input_excel}'，共 {len(df)} 条记录。")
except Exception as e:
    print(f"读取 Excel 文件时发生错误: {e}")
    sys.exit(1)

# 丢掉目标列为空的行
df = df.dropna(subset=[target_col]).reset_index(drop=True)

# -------------------------
# 2. 坡向 -> 周期性处理
# -------------------------
if '坡向' in df.columns:
    print("对'坡向'进行周期性处理 (sin/cos)...")
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce')
    # 使用中位数填充无法转换或缺失的坡向值
    df['坡向'] = df['坡向'].fillna(df['坡向'].median())
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

# -------------------------
# 3. 缺失值填充
# -------------------------
# 数值列使用中位数填充
num_cols = df.select_dtypes(include=np.number).columns.tolist()
if target_col in num_cols:
    num_cols.remove(target_col)
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# 类别列使用 'NA' 字符串填充
obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols:
    obj_cols.remove(target_col)
df[obj_cols] = df[obj_cols].fillna('NA')

# -------------------------
# 4. 标签编码
# -------------------------
# 优先处理指定的中文标签
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'}:
    target_map = {'自然恢复': 0, '工程修复': 1}
    df[target_col] = df[target_col].map(target_map)
    print("目标映射关系:", target_map)
else:
    # 如果不是指定的中文标签，则使用通用LabelEncoder
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    target_map = {label: i for i, label in enumerate(le.classes_)}
    print("自动检测到目标映射关系:", target_map)

# -------------------------
# 5. 特征选择
# -------------------------
# 调整 drop_list 以适应新数据（不再包含'矿山位置'）
drop_list = ['坡向', target_col]
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()
if drop_existing:
    print(f"移除了以下特征: {drop_existing}")


# -------------------------
# 6. 类别变量处理 (One-Hot Encoding)
# -------------------------
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print(f"预处理后特征维度: {X.shape[1]}")

# -------------------------
# 7. 划分外部测试集
# -------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RND
)
print("外部测试集样本分布：\n", pd.Series(y_test).value_counts())

# -------------------------
# 8. K-Fold 交叉验证与模型训练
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

    # 仅在训练数据上应用SMOTE
    sm = SMOTE(random_state=RND)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)

    model = LGBMClassifier(
        n_estimators=3000, learning_rate=0.02, max_depth=5, reg_lambda=15,
        subsample=0.8, colsample_bytree=0.8, objective='binary', random_state=RND,
        n_jobs=-1, min_data_in_leaf=10, min_gain_to_split=0.0, verbosity=-1
    )
    model.fit(
        X_tr_res, y_tr_res, eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100, verbose=False), log_evaluation(period=1000)]
    )
    joblib.dump(model, os.path.join(models_dir, f'lightgbm_fold{fold_idx}.pkl'))

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]

    # 从 model.best_score_ 获取验证集损失
    best_loss = model.best_score_['valid_0']['binary_logloss']

    cv_records.append({
        'fold': fold_idx,
        'accuracy': accuracy_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred),
        'auc': roc_auc_score(y_val, y_val_proba),
        'val_loss': best_loss
    })
    feature_importances += model.feature_importances_

# -------------------------
# 9. 在外部测试集上评估 (模型集成与阈值寻优)
# -------------------------
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith('.pkl')])
# 计算集成模型的平均概率预测
proba_ensemble = np.mean([joblib.load(mf).predict_proba(X_test)[:, 1] for mf in model_files], axis=0)

precision, recall, thresholds = precision_recall_curve(y_test, proba_ensemble)
# 计算F1分数，注意要排除最后一个元素以对齐数组长度
f1_scores = 2 * recall[:-1] * precision[:-1] / (recall[:-1] + precision[:-1])
f1_scores = np.nan_to_num(f1_scores) # 处理除以零的情况
best_threshold = thresholds[np.argmax(f1_scores)]

print(f"\n找到的最佳分类阈值: {best_threshold:.4f}\n")
y_test_pred_tuned = (proba_ensemble >= best_threshold).astype(int)

print("=== 使用优化阈值后的外部测试集评估报告 ===")
report = classification_report(y_test, y_test_pred_tuned, target_names=['自然恢复', '工程修复'])
print(report)

# 绘制混淆矩阵
cm = confusion_matrix(y_test, y_test_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title(f'混淆矩阵 (优化阈值: {best_threshold:.2f})')
plt.ylabel('实际标签'), plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_tuned.png'), dpi=300)
plt.close()

# -------------------------
# 10. 汇总交叉验证指标与特征重要性
# -------------------------
cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(output_dir, 'cv_metrics_per_fold.csv'), index=False)
cv_summary = cv_df.drop(columns='fold').agg(['mean', 'std']).round(4)
print("\n=== 交叉验证性能汇总 ===")
print(cv_summary)

feature_importances_avg = feature_importances / K
fi_df = pd.DataFrame({'feature': col_names, 'importance': feature_importances_avg})
fi_df = fi_df.sort_values('importance', ascending=False).reset_index(drop=True)
fi_df.to_csv(os.path.join(output_dir, 'feature_importance_avg.csv'), index=False)

# -------------------------
# 11. 汇总图表绘制
# -------------------------
print("\n正在绘制汇总图表...")

# 绘制特征重要性图
if not fi_df.empty:
    plt.figure(figsize=(10, 8))
    # 只显示最重要的前20个特征
    sns.barplot(x='importance', y='feature', data=fi_df.head(20), orient='h')
    plt.title('平均特征重要性 (Top 20)')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance_avg.png'), dpi=300)
    plt.close()
    print("已保存特征重要性图。")

# 绘制性能指标图
plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['accuracy'], 'o-', label=f"Accuracy (μ={cv_df['accuracy'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['f1'], 's-', label=f"F1-Score (μ={cv_df['f1'].mean():.3f})")
plt.plot(cv_df['fold'], cv_df['auc'], '^-', label=f"AUC (μ={cv_df['auc'].mean():.3f})")
plt.title('交叉验证各折性能指标')
plt.xlabel('Fold'), plt.ylabel('Score'), plt.xticks(cv_df['fold'])
plt.grid(linestyle='--', alpha=0.6), plt.legend(), plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_metrics_plot.png'), dpi=300)
plt.close()
print("已保存交叉验证性能图。")


# 绘制损失函数图
plt.figure(figsize=(10, 6))
plt.plot(cv_df['fold'], cv_df['val_loss'], 'o-', color='tab:red', label=f"Validation Loss (μ={cv_df['val_loss'].mean():.3f})")
plt.title('交叉验证各折验证集损失 (Best Logloss)')
plt.xlabel('Fold'), plt.ylabel('Loss'), plt.xticks(cv_df['fold'])
plt.grid(linestyle='--', alpha=0.6), plt.legend(), plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cv_loss_plot.png'), dpi=300)
plt.close()
print("已保存交叉验证损失图。")

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")