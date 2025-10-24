# -*- coding: utf-8 -*-
"""
Mine Restoration Classification - LightGBM (v7.1, Basic Binary Classification - Corrected)

- [修正] 修复了 numpy.deg_to_rad 的拼写错误，应为 numpy.deg2rad。
- 移除 K-Fold 交叉验证模块。
- 移除 SMOTE 过采样模块。
- 移除模型集成与阈值寻优。
- 保留核心的数据读取、预处理、单次训练与评估流程。
- 最终在独立的测试集上评估模型性能并可视化特征重要性。
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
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
parser = argparse.ArgumentParser(description="LightGBM 基础二分类模型训练脚本 (v7.1)")
parser.add_argument('--input', type=str, default='train_all_points.xlsx', help='输入训练数据的 Excel 文件路径')
parser.add_argument('--target', type=str, default='修复模式', help='目标变量（标签）的列名')
parser.add_argument('--out', type=str, default='output_lightgbm_v7_2_basic', help='输出结果的目录')
parser.add_argument('--test-size', type=float, default=0.25, help='测试集所占的比例')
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
TEST_SIZE = args.test_size
RND = args.random_state

os.makedirs(output_dir, exist_ok=True)

# -------------------------
# 1. 读取数据
# -------------------------
if not os.path.exists(input_excel):
    print(f"错误: 输入文件 '{input_excel}' 不存在。请检查路径或使用 --input 参数指定正确的文件。")
    sys.exit(1)

try:
    df = pd.read_excel(input_excel)
    print(f"成功读取文件 '{input_excel}'，共 {len(df)} 条记录。")
except Exception as e:
    print(f"读取 Excel 文件时发生错误: {e}")
    sys.exit(1)

# 丢掉目标列为空的行
df = df.dropna(subset=[target_col]).reset_index(drop=True)

# -------------------------
# 2. 特征工程与预处理
# -------------------------
# 坡向 -> 周期性处理
if '坡向' in df.columns:
    print("对'坡向'进行周期性处理 (sin/cos)...")
    df['坡向'] = pd.to_numeric(df['坡向'], errors='coerce')
    df['坡向'] = df['坡向'].fillna(df['坡向'].median())
    # *** 修正此处的函数名 ***
    aspect_rad = np.deg2rad(df['坡向'])
    df['坡向_sin'] = np.sin(aspect_rad)
    df['坡向_cos'] = np.cos(aspect_rad)

# 缺失值填充
num_cols = df.select_dtypes(include=np.number).columns.tolist()
if target_col in num_cols:
    num_cols.remove(target_col)
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in obj_cols:
    obj_cols.remove(target_col)
df[obj_cols] = df[obj_cols].fillna('NA')

# 标签编码
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'}:
    target_map = {'自然恢复': 0, '工程修复': 1}
    df[target_col] = df[target_col].map(target_map)
    print("目标映射关系:", target_map)
else:
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    target_map = {label: i for i, label in enumerate(le.classes_)}
    print("自动检测到目标映射关系:", target_map)

# 特征选择
drop_list = ['矿山位置', '坡向', target_col]
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()

# 类别变量 One-Hot Encoding
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print(f"预处理后特征维度: {X.shape[1]}")

# -------------------------
# 3. 划分训练集、验证集与测试集
# -------------------------
# 首先，划分出最终的测试集
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RND
)
# 然后，从剩余数据中划分出训练集和用于早停的验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, stratify=y_train_val, random_state=RND
)

print(f"训练集样本数: {len(X_train)}")
print(f"验证集样本数: {len(X_val)}")
print(f"测试集样本数: {len(X_test)}")
print("测试集样本分布：\n", pd.Series(y_test).value_counts())

# -------------------------
# 4. 模型训练
# -------------------------
print("\n=== 开始训练 LightGBM 模型 ===")
model = LGBMClassifier(
    n_estimators=3000, learning_rate=0.02, max_depth=5, reg_lambda=15,
    subsample=0.8, colsample_bytree=0.8, objective='binary', random_state=RND,
    n_jobs=-1, min_data_in_leaf=10, min_gain_to_split=0.0, verbosity=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="binary_logloss",
    callbacks=[early_stopping(stopping_rounds=100, verbose=True), log_evaluation(period=500)]
)

# 保存训练好的模型
joblib.dump(model, os.path.join(output_dir, 'lightgbm_model.pkl'))
print("\n模型训练完成并已保存。")

# -------------------------
# 5. 在测试集上评估模型
# -------------------------
print("\n=== 在测试集上评估最终模型 ===")
y_test_pred = model.predict(X_test)
y_test_proba = model.predict_proba(X_test)[:, 1]

# 计算各项指标
accuracy = accuracy_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)
auc = roc_auc_score(y_test, y_test_proba)

print(f"测试集 Accuracy: {accuracy:.4f}")
print(f"测试集 F1-Score: {f1:.4f}")
print(f"测试集 AUC: {auc:.4f}\n")

# 打印详细的分类报告
report = classification_report(y_test, y_test_pred, target_names=['自然恢复', '工程修复'])
print("分类报告:\n", report)

# -------------------------
# 6. 结果可视化
# -------------------------
print("正在生成可视化图表...")

# 绘制混淆矩阵
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title('混淆矩阵 (测试集)')
plt.ylabel('实际标签'), plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
plt.close()
print("已保存混淆矩阵图。")

# 绘制特征重要性图
fi_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False).reset_index(drop=True)

plt.figure(figsize=(10, 8))
# 显示最重要的前20个特征
sns.barplot(x='importance', y='feature', data=fi_df.head(20), orient='h')
plt.title('特征重要性 (Top 20)')
plt.xlabel('重要性')
plt.ylabel('特征')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
plt.close()
print("已保存特征重要性图。")

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")