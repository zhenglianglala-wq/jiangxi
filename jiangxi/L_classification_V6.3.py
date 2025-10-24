"""
Mine Restoration Classification - LightGBM (v6.3, SMOTE + K-Fold + Callbacks)
- 修复 drop KeyError 问题
- 在每折上独立做 SMOTE
- 保存每折模型、学习曲线、并汇总指标与特征重要性
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score, f1_score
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
parser.add_argument('--out', type=str, default='output_lightgbm_v6_3', help='输出目录')
parser.add_argument('--kfold', type=int, default=5, help='K-Fold 的折数')
parser.add_argument('--random-state', type=int, default=42, help='随机种子')
args = parser.parse_args()

input_excel = args.input
target_col = args.target
output_dir = args.out
K = args.kfold
RND = args.random_state

os.makedirs(output_dir, exist_ok=True)

# -------------------------
# 1. 读取数据
# -------------------------
df = pd.read_excel(input_excel)
print(f"读取文件 {input_excel}，共 {len(df)} 条记录。")

# 丢掉没有目标的行
df = df.dropna(subset=[target_col]).reset_index(drop=True)

# -------------------------
# 2. 坡向 -> 方位
# -------------------------
def aspect_to_direction(aspect):
    try:
        if pd.isna(aspect):
            return np.nan
        a = float(aspect) % 360
        if (0 <= a < 22.5) or (337.5 <= a <= 360):
            return 'N'
        if 22.5 <= a < 67.5:
            return 'NE'
        if 67.5 <= a < 112.5:
            return 'E'
        if 112.5 <= a < 157.5:
            return 'SE'
        if 157.5 <= a < 202.5:
            return 'S'
        if 202.5 <= a < 247.5:
            return 'SW'
        if 247.5 <= a < 292.5:
            return 'W'
        if 292.5 <= a < 337.5:
            return 'NW'
    except Exception:
        return np.nan
    return np.nan

if '坡向' in df.columns:
    df['坡向_类别'] = df['坡向'].apply(aspect_to_direction)

# -------------------------
# 3. 缺失值填充（数值中位数、类别填充 'NA'）
# -------------------------
# 数值列中位数填充
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# 若目标是数值列，则不要把目标包含进来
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
# 尝试把目标映射到 0/1；若不是中文标签，则使用 LabelEncoder
if set(df[target_col].unique()) >= {'自然恢复', '工程修复'} or set(df[target_col].unique()) <= {'自然恢复', '工程修复'}:
    df[target_col] = df[target_col].map({'自然恢复': 0, '工程修复': 1})
else:
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))

# -------------------------
# 5. 特征选择（安全删除不存在的列）
# -------------------------
# 这里默认去掉 ['矿山位置']（如果存在）和目标列；你可以根据实际情况调整 drop_list
drop_list = ['矿山位置', target_col]
drop_existing = [c for c in drop_list if c in df.columns]
X = df.drop(columns=drop_existing).copy()
y = df[target_col].copy()

# -------------------------
# 6. 类别变量处理：one-hot（对少量类别的列）— 保守策略
# -------------------------
# 选择需要 one-hot 的类别列：非数值列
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
    # SMOTE 只针对训练子集
    sm = SMOTE(random_state=RND)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
    print("SMOTE 后分布：", np.bincount(y_tr_res))

    # LightGBM 初始化（每折独立）
    model = LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.02,
        max_depth=5,
        reg_lambda=15,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary',
        random_state=RND,
        n_jobs=-1,
        min_data_in_leaf=10,
        min_gain_to_split=0.0,
        verbosity=-1
)


    # 训练（callbacks 替代 verbose）
    model.fit(
        X_tr_res,
        y_tr_res,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )

    # 保存模型
    model_path = os.path.join(models_dir, f'lightgbm_fold{fold_idx}.pkl')
    joblib.dump(model, model_path)

    # 验证评估
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)
    auc_score = roc_auc_score(y_val, y_val_proba)
    print(f"Fold {fold_idx} - Acc: {acc:.4f}, F1: {f1:.4f}, AUC: {auc_score:.4f}")

    cv_records.append({'fold': fold_idx, 'accuracy': acc, 'f1': f1, 'auc': auc_score})

    # 学习曲线（每折）
    try:
        res = model.evals_result_
        if 'training' in res and 'binary_logloss' in res['training']:
            train_loss = res['training']['binary_logloss']
            val_loss = res.get('valid_1', {}).get('binary_logloss') or res.get('valid_0', {}).get('binary_logloss') \
                       or res.get('valid', {}).get('binary_logloss')
            plt.figure(figsize=(8, 4))
            plt.plot(train_loss, label='train loss')
            if val_loss is not None:
                plt.plot(val_loss, label='val loss')
            plt.title(f'Fold {fold_idx} Loss')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'loss_fold{fold_idx}.png'), dpi=200)
            plt.close()
    except Exception:
        pass

    # 收集特征重要性（分数相加，最后平均）
    try:
        fi = model.feature_importances_
        if len(fi) == len(feature_importances):
            feature_importances += fi
        else:
            print("警告：特征重要性长度与特征数不匹配，跳过该折的 FI 累加。")
    except Exception as e:
        print("获取特征重要性失败：", e)

# -------------------------
# 9. 在外部测试集上评估（使用第一个 fold 的模型，或选择 ensemble）
# -------------------------
# 选择集成：对所有 fold 模型的概率取平均作为最终预测（更稳健）
model_files = sorted([os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.endswith('.pkl')])
proba_ensemble = np.zeros(len(X_test))
for mf in model_files:
    m = joblib.load(mf)
    proba_ensemble += m.predict_proba(X_test)[:, 1]
proba_ensemble /= len(model_files)
y_test_pred = (proba_ensemble >= 0.5).astype(int)
y_test_proba = proba_ensemble

test_acc = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_proba)

print("\n=== 外部测试集评估（模型集合平均概率） ===")
print(f"Test Acc: {test_acc:.4f}, F1: {test_f1:.4f}, AUC: {test_auc:.4f}")
print(classification_report(y_test, y_test_pred, target_names=['自然恢复', '工程修复']))

# 混淆矩阵
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['自然恢复', '工程修复'], yticklabels=['自然恢复', '工程修复'])
plt.title('混淆矩阵 (LightGBM v6.3)')
plt.ylabel('实际标签')
plt.xlabel('预测标签')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_test.png'), dpi=300)
plt.close()

# ROC 曲线
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {test_auc:.3f}')
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.title('ROC 曲线 (LightGBM v6.3)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'roc_curve_test.png'), dpi=300)
plt.close()

# -------------------------
# 10. 汇总 CV 指标与特征重要性
# -------------------------
cv_df = pd.DataFrame(cv_records)
cv_df.to_csv(os.path.join(output_dir, 'cv_metrics_per_fold.csv'), index=False)

cv_summary = {
    'accuracy_mean': cv_df['accuracy'].mean(),
    'accuracy_std': cv_df['accuracy'].std(),
    'f1_mean': cv_df['f1'].mean(),
    'f1_std': cv_df['f1'].std(),
    'auc_mean': cv_df['auc'].mean(),
    'auc_std': cv_df['auc'].std()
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
else:
    print("没有收集到有效的特征重要性。")

# 保存 ensemble 模型（以文件列表形式）
with open(os.path.join(output_dir, 'ensemble_models_list.txt'), 'w', encoding='utf-8') as f:
    for mf in model_files:
        f.write(mf + '\n')

# 保存最终测试汇总
with open(os.path.join(output_dir, 'test_summary.txt'), 'w', encoding='utf-8') as f:
    f.write(f"Test Acc: {test_acc:.4f}\\nTest F1: {test_f1:.4f}\\nTest AUC: {test_auc:.4f}\\n")
    f.write("\\nCV Summary:\\n")
    f.write(str(cv_summary))

print(f"\n✅ 全部完成，结果保存在目录：{output_dir}/")
