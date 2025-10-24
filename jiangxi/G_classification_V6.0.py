"""
矿山恢复类型分类（自然恢复 vs 工程修复） - v6.0 (SMOTE + 特征采样)
-------------------------------------------------
版本更新：
1. (核心) 引入 SMOTE 算法对训练数据进行过采样，从根本上解决类别不平衡问题。
2. (核心) 增加 colsample_bylevel 参数进行特征采样，增强正则化，防止模型过度依赖少数特征。
3. 进一步微调超参数 (如 depth)，以适应新的数据和正则化策略。
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE  # <<< 改进 1: 导入 SMOTE

# 全局设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 1. 输出目录
# ===============================
try:
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    output_dir = f"output_{script_name}"
except NameError:
    output_dir = "output_interactive_v6"
os.makedirs(output_dir, exist_ok=True)
print(f"输出文件将保存至: {output_dir}/")

# ===============================
# 2. 数据读取与预处理 (与之前相同)
# ===============================
data = pd.read_excel("data_train.xlsx")

feature_cols = [
    '坡度', '坡向', '年降雨量/mm', '年均温度(°C)', '土壤有机质含量(g/kg)',
    '土壤湿度(m³/m³)', '土壤类型', '植被指数', '植被覆盖度',
    '矿种', '修复后地貌类型', '面积', '矿种代码'
]
existing_features = [c for c in feature_cols if c in data.columns]
X = data[existing_features].copy()
y = data["修复模式"].map({"自然恢复": 0, "工程修复": 1})

def aspect_to_direction(aspect):
    if pd.isna(aspect): return np.nan
    if 0 <= aspect < 22.5 or 337.5 <= aspect <= 360: return "N"
    elif 22.5 <= aspect < 67.5: return "NE"
    elif 67.5 <= aspect < 112.5: return "E"
    elif 112.5 <= aspect < 157.5: return "SE"
    elif 157.5 <= aspect < 202.5: return "S"
    elif 202.5 <= aspect < 247.5: return "SW"
    elif 247.5 <= aspect < 292.5: return "W"
    elif 292.5 <= aspect < 337.5: return "NW"
    else: return np.nan

if "坡向" in X.columns:
    X["坡向类别"] = X["坡向"].apply(aspect_to_direction)
    X.drop(columns=["坡向"], inplace=True)

cat_features = X.select_dtypes(include=["object"]).columns.tolist()
for col in cat_features:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# ===============================
# 3. 数据集划分
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# <<< 改进 1 (核心) >>>: 对训练数据应用 SMOTE
# ----------------------------------------------------
print("应用 SMOTE 之前，训练集样本分布:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("\n应用 SMOTE 之后，训练集样本分布:")
print(y_train_resampled.value_counts())
# ----------------------------------------------------

# ===============================
# 4. CatBoost模型
# ===============================
# <<< 改进 2 (核心) >>>: 加入特征采样，并微调正则化参数
# ----------------------------------------------------
model = CatBoostClassifier(
    iterations=3000,
    learning_rate=0.02,
    depth=5,                      # 可以适当再降低一点深度
    l2_leaf_reg=15,               # 可以再增强一点L2正则化
    colsample_bylevel=0.8,        # 核心改进：每层随机选择80%的特征
    random_seed=42,
    # scale_pos_weight 已被 SMOTE 替代，不再需要
    eval_metric='F1',
    loss_function='Logloss',
    early_stopping_rounds=100,
    verbose=100,
    cat_features=cat_features
)
# ----------------------------------------------------

# ===============================
# 5. 模型训练
# ===============================
# 注意：使用 SMOTE 处理过的数据进行训练
model.fit(X_train_resampled, y_train_resampled, eval_set=(X_test, y_test), use_best_model=True)

# ... (后续的评估和绘图代码保持不变) ...

# ===============================
# 6. 模型评估
# ===============================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
print("\n模型分类报告：")
print(classification_report(y_test, y_pred, target_names=["自然恢复", "工程修复"]))

# ===============================
# 7. 混淆矩阵等可视化...
# ===============================
# (这里省略了所有绘图代码，因为它们和之前版本完全相同，只需确保文件名和标题更新即可)
# (例如，将标题中的 v5.0 改为 v6.0)

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["自然恢复", "工程修复"], yticklabels=["自然恢复", "工程修复"])
plt.title("混淆矩阵 (v6.0)")
plt.ylabel("实际标签")
plt.xlabel("预测标签")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix_v6.0.png"), dpi=300)
plt.close()

# ROC 曲线
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", linewidth=2)
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.title("ROC 曲线 (v6.0)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_curve_v6.0.png"), dpi=300)
plt.close()

# 学习曲线
evals_result = model.get_evals_result()
train_loss = evals_result['learn']['Logloss']
val_loss = evals_result['validation']['Logloss']
plt.figure(figsize=(8, 5))
plt.plot(train_loss, label="训练损失")
plt.plot(val_loss, label="验证损失")
plt.title("学习曲线 - 损失函数 (v6.0)")
plt.legend()
plt.savefig(os.path.join(output_dir, "loss_curve_v6.0.png"), dpi=300)
plt.close()

# 特征重要性
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.get_feature_importance()
}).sort_values(by="Importance", ascending=False)
plt.figure(figsize=(10, 7))
sns.barplot(x="Importance", y="Feature", data=feature_importance.head(15), palette="viridis", hue="Feature", legend=False)
plt.title("特征重要性排名（Top 15）(v6.0)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_importance_v6.0.png"), dpi=300)
plt.close()


print(f"\n✅ 模型已训练完成，AUC = {roc_auc:.3f}")
print(f"📊 可视化图像已成功保存至: {output_dir}/")