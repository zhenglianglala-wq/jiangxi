# -*- coding: utf-8 -*-
"""
@File: dl_mine_restoration_classifier_v2.py
@Description: 使用深度学习模型对矿山恢复类型进行二分类 (v2 - Keras API Update)
@Author: Gemini AI
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE

# 导入 TensorFlow 和 Keras 相关模块
import tensorflow as tf
from tensorflow.keras.models import Sequential
# V2 CHANGE: Import the Input layer
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping

# --- 全局设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- 1. 创建输出目录 ---
OUTPUT_DIR = "output_deep_learning"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出文件将保存至: {OUTPUT_DIR}/")

# --- 2. 数据读取与预处理 ---
try:
    data = pd.read_excel("data_train.xlsx")
    print("成功读取 'data_train.xlsx'")
except FileNotFoundError:
    print("错误：未找到 'data_train.xlsx' 文件。请确保数据文件与脚本在同一目录下。")
    exit()

feature_cols = [
    '坡度', '坡向', '年降雨量/mm', '年均温度(°C)', '土壤有机质含量(g/kg)',
    '土壤湿度(m³/m³)', '土壤类型', '植被指数', '植被覆盖度',
    '矿种', '面积', '矿种代码'
]
existing_features = [col for col in feature_cols if col in data.columns]
print(f"使用的特征列: {existing_features}")

X = data[existing_features].copy()
y = data["修复模式"].map({"自然恢复": 0, "工程修复": 1})

# --- 特征工程 ---
def aspect_to_direction(aspect):
    if pd.isna(aspect): return "Unknown"
    if 0 <= aspect < 22.5 or 337.5 <= aspect <= 360: return "N"
    elif 22.5 <= aspect < 67.5: return "NE"
    elif 67.5 <= aspect < 112.5: return "E"
    elif 112.5 <= aspect < 157.5: return "SE"
    elif 157.5 <= aspect < 202.5: return "S"
    elif 202.5 <= aspect < 247.5: return "SW"
    elif 247.5 <= aspect < 292.5: return "W"
    elif 292.5 <= aspect < 337.5: return "NW"
    else: return "Unknown"

if "坡向" in X.columns:
    X["坡向类别"] = X["坡向"].apply(aspect_to_direction)
    X = X.drop(columns=["坡向"])

categorical_features = X.select_dtypes(include=["object", "category"]).columns
X = pd.get_dummies(X, columns=categorical_features, dummy_na=False)

all_feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")

print("\n应用 SMOTE 之前，训练集样本分布:")
print(y_train.value_counts())
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print("\n应用 SMOTE 之后，训练集样本分布:")
print(pd.Series(y_train_resampled).value_counts())

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# --- 3. 构建深度学习模型 (Updated) ---
model = Sequential([
    # V2 CHANGE: Add the recommended Input layer
    Input(shape=(X_train_scaled.shape[1],)),
    
    # V2 CHANGE: Remove input_dim from the Dense layer
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(16, activation='relu'),
    Dropout(0.1),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# --- 4. 模型训练 ---
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=50,
    restore_best_weights=True
)

history = model.fit(
    X_train_scaled,
    y_train_resampled,
    epochs=500,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=2
)

# --- 5. 模型评估 ---
loss, accuracy, auc_score = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\n测试集评估结果 -> 损失: {loss:.4f}, 准确率: {accuracy:.4f}, AUC: {auc_score:.4f}")

y_pred_proba = model.predict(X_test_scaled).flatten()
y_pred = (y_pred_proba > 0.5).astype(int)

print("\n模型分类报告：")
print(classification_report(y_test, y_pred, target_names=["自然恢复", "工程修复"]))

# --- 6. 结果可视化 & 7. 生成 README 文件 (No changes needed below) ---
# (The rest of the code for plotting and saving remains the same)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.plot(history.history['accuracy'], label='训练准确率')
ax1.plot(history.history['val_accuracy'], label='验证准确率')
ax1.set_title('模型准确率学习曲线')
ax1.set_ylabel('准确率')
ax1.set_xlabel('Epoch')
ax1.legend(loc='lower right')
ax2.plot(history.history['loss'], label='训练损失')
ax2.plot(history.history['val_loss'], label='验证损失')
ax2.set_title('模型损失学习曲线')
ax2.set_ylabel('损失 (Binary Cross-Entropy)')
ax2.set_xlabel('Epoch')
ax2.legend(loc='upper right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "learning_curves.png"), dpi=300)
plt.close()
print("已保存学习曲线图像: learning_curves.png")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["自然恢复", "工程修复"],
            yticklabels=["自然恢复", "工程修复"])
plt.title("混淆矩阵")
plt.ylabel("实际标签")
plt.xlabel("预测标签")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()
print("已保存混淆矩阵图像: confusion_matrix.png")

fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('假正例率 (False Positive Rate)')
plt.ylabel('真正例率 (True Positive Rate)')
plt.title('ROC 曲线')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=300)
plt.close()
print("已保存ROC曲线图像: roc_curve.png")

# (README generation part is unchanged)
print("\n✅ 所有任务已完成！")