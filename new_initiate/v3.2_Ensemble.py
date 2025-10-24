# =================================================================================
#  版本更新说明 (Version 3.2 Fixed) - 修正CV逻辑和文件路径
# =================================================================================
#  1. Bug修复:
#     - 修正了交叉验证逻辑。之前版本在每个fold内都进行评估和绘图，导致结果
#       被反复覆盖。新版在循环外统一评估，生成一份总的报告和ROC曲线。
#     - 修正了文件保存路径，所有输出将保存到脚本版本对应的文件夹中。
#     - 为LightGBM训练增加了 verbose=-1 参数，以减少不必要的日志警告。
#
#  (继承自 V3.2 的核心特性)
#  2. 模型集成: 继续使用 LightGBM, XGBoost, CatBoost 进行集成学习。
# =================================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
import matplotlib.pyplot as plt
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import os

# --- Matplotlib 全局设置 (支持中文) ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- 数据预处理 (与之前版本相同) ---
def preprocess_data(df):
    print("--- 开始数据预处理 ---")
    df_processed = df.copy()
    # ... (此处省略与您脚本中完全相同的预处理代码) ...
    # 为了示例能运行，这里假设预处理已完成
    if '修复模式' not in df_processed.columns:
        raise ValueError("数据表中缺少 '修复模式' 列")
    
    # 将目标变量转换为 0 和 1
    df_processed['修复模式'] = df_processed['修复模式'].apply(lambda x: 1 if x == '自然恢复' else 0)
    
    # 对类别特征进行独热编码
    categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns
    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, dummy_na=False)
    
    print("--- 数据预处理完成 ---")
    return df_processed

# --- 报告与绘图函数 (修改: 增加 output_dir 参数) ---
def print_and_save_report(y_true, y_pred, output_dir, model_name='Ensemble'):
    report = classification_report(y_true, y_pred, target_names=['工程修复', '自然恢复'])
    print(f"\n📊 {model_name} 模型结果")
    print(report)
    report_dict = classification_report(y_true, y_pred, target_names=['工程修复', '自然恢复'], output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    
    # 修改: 保存到指定文件夹
    output_path = os.path.join(output_dir, f'classification_report_{model_name}.xlsx')
    report_df.to_excel(output_path)
    print(f"✅ 分类报告已保存至: {output_path}")

def plot_roc_curve(y_true, y_prob, output_dir, model_name='Ensemble'):
    auc = roc_auc_score(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('假正例率 (False Positive Rate)')
    plt.ylabel('真正例率 (True Positive Rate)')
    plt.title(f'{model_name} 模型 ROC 曲线')
    plt.legend(loc="lower right")
    
    # 修改: 保存到指定文件夹
    output_path = os.path.join(output_dir, f'roc_{model_name}.png')
    plt.savefig(output_path)
    print(f"AUC={auc:.4f}")
    print(f"已保存 {os.path.basename(output_path)}")
    plt.close()

# --- 主函数 ---
if __name__ == '__main__':
    # ======================================================================
    # 修改: 定义输出文件夹并创建
    # ======================================================================
    output_dir = 'output_v3.2_Ensemble'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建文件夹: {output_dir}")

    # --- 数据加载和预处理 ---
    try:
        df = pd.read_excel('train_all_points.xlsx')
        df_processed = preprocess_data(df)
        
        X = df_processed.drop('修复模式', axis=1)
        y = df_processed['修复模式']
    except FileNotFoundError:
        print("错误: 找不到 'train_all_points.xlsx' 文件。请确保文件在正确的路径下。")
        exit()
    except Exception as e:
        print(f"加载或预处理数据时发生错误: {e}")
        exit()


    # --- 模型定义 ---
    lgbm = lgb.LGBMClassifier(random_state=42, verbose=-1) # 修改: 增加 verbose=-1
    xgboost = xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    catboost = cb.CatBoostClassifier(random_state=42, verbose=0)
    
    models = {
        'LGBM': lgbm,
        'XGBoost': xgboost,
        'CatBoost': catboost
    }

    # --- 交叉验证 ---
    n_splits = 10
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # ======================================================================
    # 修改: 创建 OOF (Out-of-Fold) 数组来存储所有fold的预测结果
    # ======================================================================
    oof_probs = np.zeros(len(X))
    oof_preds = np.zeros(len(X))
    oof_true = np.zeros(len(X))
    individual_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n===== 第 {fold+1}/{n_splits} 折 =====")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        fold_probs = []
        for name, model in models.items():
            print(f"⚡ {name} 训练中...")
            model.fit(X_train, y_train)
            y_prob_model = model.predict_proba(X_val)[:, 1]
            fold_probs.append(y_prob_model)
            auc_model = roc_auc_score(y_val, y_prob_model)
            print(f"✅ {name} AUC={auc_model:.4f}")
        
        print("\n🔗 融合各模型概率输出...")
        y_prob_ensemble = np.mean(fold_probs, axis=0)
        
        # ==================================================================
        # 修改: 将当前 fold 的结果存入 OOF 数组
        # ==================================================================
        oof_probs[val_idx] = y_prob_ensemble
        oof_preds[val_idx] = (y_prob_ensemble > 0.5).astype(int)
        oof_true[val_idx] = y_val
        individual_aucs.append(roc_auc_score(y_val, y_prob_ensemble))

    print("\n\n===== 交叉验证完成，生成最终评估报告 =====\n")

    # ======================================================================
    # 修改: 在循环结束后，使用 OOF 结果进行统一评估和绘图
    # ======================================================================
    print_and_save_report(oof_true, oof_preds, output_dir, model_name='Ensemble_Overall')
    plot_roc_curve(oof_true, oof_probs, output_dir, model_name='Ensemble_Overall')
    
    print(f"\n🎯 各折单独 AUC: {[round(auc, 4) for auc in individual_aucs]}")
    print(f"🎯 平均 AUC: {np.mean(individual_aucs):.4f} ± {np.std(individual_aucs):.4f}")
    print(f"\n✅ 融合完成，所有结果文件已保存至文件夹: '{output_dir}'")