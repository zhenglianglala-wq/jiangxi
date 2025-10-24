# =================================================================================
#  版本更新说明 (Version 2.1.2) - 增加损失函数图
# =================================================================================
#  1. 新增功能:
#     - 在最终模型训练后，生成并保存模型的损失函数曲线图。
#     - 该图表可以直观地展示模型在训练集和验证集上的性能变化，
#       有助于判断模型是否存在过拟合或欠拟合。
#
#  (继承自 V2.1.1 的核心特性)
#  2. Bug修复:
#     - 移除了 'device': 'gpu' 参数，使用CPU进行稳定训练。
#  3. 功能补全:
#     - 包含最终模型的可视化图表和Excel报告功能。
#  4. 自动化寻优:
#     - 继续使用 Optuna 寻找最佳参数。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from sklearn.model_selection import learning_curve, StratifiedKFold, cross_val_score, cross_val_predict, train_test_split # 新增: 导入 train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, roc_curve, confusion_matrix
import warnings
import sys
import os
import traceback

# --- 忽略警告信息 ---
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- Matplotlib 全局设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# --- 日志类 ---
class Logger:
    def __init__(self, filepath, terminal_on=True):
        self.terminal = sys.stdout
        self.log_file = open(filepath, 'w', encoding='utf-8')
        self.terminal_on = terminal_on
    def write(self, message):
        if self.terminal_on: self.terminal.write(message)
        self.log_file.write(message)
    def flush(self):
        if self.terminal_on: self.terminal.flush()
        self.log_file.flush()
    def close(self):
        self.log_file.close()


# --- 数据加载 ---
def load_data(filepath):
    try:
        df = pd.read_excel(filepath)
        print("Excel 文件加载成功！")
        print(f"数据维度: {df.shape}")
        return df
    except Exception as e:
        print(f"错误：读取文件时发生: {e}")
        return None


# --- 数据预处理 ---
def preprocess_data(df):
    print("\n--- 开始数据预处理 ---")
    df_processed = df.copy()
    df_processed.columns = df_processed.columns.str.strip()

    if '植被指数' in df_processed.columns:
        df_processed = df_processed.drop('植被指数', axis=1)
        print("已移除冗余特征: '植被指数'")

    target_encoder = LabelEncoder()
    df_processed['修复模式'] = target_encoder.fit_transform(df_processed['修复模式'])
    print(f"目标变量 '修复模式' 编码映射: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

    aspect_deg = df_processed['坡向']
    df_processed['坡向_cos'] = np.cos(np.deg2rad(aspect_deg))
    df_processed['坡向_sin'] = np.sin(np.deg2rad(aspect_deg))
    df_processed = df_processed.drop('坡向', axis=1)
    print("已对 '坡向' 进行周期性特征工程 (sin/cos变换)。")

    categorical_cols = ['土壤类型', '矿种']
    for col in categorical_cols:
        if col in df_processed.columns and df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)
            print(f"已使用众数 '{mode_val}' 填充 '{col}' 列的缺失值。")

    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, prefix=categorical_cols)
    print("已对 '土壤类型' 和 '矿种' 进行One-Hot编码。")

    numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_features:
        if df_processed[col].isnull().any():
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"已使用中位数 '{median_val:.4f}' 填充数值特征 '{col}' 的缺失值。")

    print("--- 数据预处理完成 ---\n")
    return df_processed, target_encoder


# --- 定义Optuna优化目标函数 ---
def objective(trial, X, y):
    params = {
        'objective': 'binary',
        'random_state': 42,
        'verbose': -1,
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': trial.suggest_int('num_leaves', 10, 30),
        'max_depth': trial.suggest_int('max_depth', 4, 8),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 0.1, 10.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1.0, 20.0),
    }
    
    scale_pos_weight = trial.suggest_uniform('scale_pos_weight', 1.0, 2.0)

    model = lgb.LGBMClassifier(**params, scale_pos_weight=scale_pos_weight)
    cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
    
    return np.mean(cv_scores)

# --- 可视化 ---
# 新增: 函数增加 evals_result 参数以接收训练历史
def visualize_results(final_model, X, y, y_true_cv, y_pred_cv, y_pred_proba_cv, evals_result, output_dir):
    print("\n--- 开始生成并保存可视化图表 ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}
    
    plot1_path = os.path.join(output_dir, 'output_2.1.1_learning_curve.png')
    plot2_path = os.path.join(output_dir, 'output_2.1.1_roc_curve.png')
    plot3_path = os.path.join(output_dir, 'output_2.1.1_feature_importance.png')
    plot4_path = os.path.join(output_dir, 'output_2.1.1_confusion_matrix.png')
    plot5_path = os.path.join(output_dir, 'output_2.1.1_loss_curve.png') # 新增: 损失函数图路径

    # 学习曲线
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=final_model, X=X, y=y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
    )
    train_mean = np.mean(train_scores, axis=1); test_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(10, 6)); plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分'); plt.plot(train_sizes, test_mean, 'o-', color='red', label='交叉验证得分'); plt.title('学习曲线 (Learning Curve)', fontproperties=font, fontsize=16); plt.xlabel('训练样本数量', fontproperties=font); plt.ylabel('准确率 (Accuracy)', fontproperties=font); plt.legend(loc='best', prop=font); plt.grid(True)
    plt.savefig(plot1_path); print(f"学习曲线图已保存至: {plot1_path}"); plt.close()

    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true_cv, y_pred_proba_cv); auc = roc_auc_score(y_true_cv, y_pred_proba_cv)
    plt.figure(figsize=(8, 7)); plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.2f})'); plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--'); plt.xlabel('假正例率 (FPR)', fontproperties=font); plt.ylabel('真正例率 (TPR)', fontproperties=font); plt.title('ROC 曲线 (基于10折交叉验证)', fontproperties=font, fontsize=16); plt.legend(loc="lower right", prop=font); plt.grid(True)
    plt.savefig(plot2_path); print(f"ROC曲线图已保存至: {plot2_path}"); plt.close()

    # 特征重要性
    fig, ax = plt.subplots(figsize=(12, 10)); lgb.plot_importance(final_model, ax=ax, max_num_features=30, height=0.8); ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16); plt.tight_layout()
    plt.savefig(plot3_path); print(f"特征重要性图已保存至: {plot3_path}"); plt.close()

    # 混淆矩阵
    fig, ax = plt.subplots(figsize=(8, 7)); disp = ConfusionMatrixDisplay(confusion_matrix(y_true_cv, y_pred_cv), display_labels=['工程修复', '自然恢复']); disp.plot(ax=ax, cmap='Blues'); plt.title('混淆矩阵 (基于10折交叉验证)', fontproperties=font, fontsize=16)
    plt.savefig(plot4_path); print(f"混淆矩阵图已保存至: {plot4_path}"); plt.close()
    
    # ======================================================================
    # 新增: 绘制并保存损失函数曲线图
    # ======================================================================
    plt.figure(figsize=(10, 6))
    plt.plot(evals_result['training']['binary_logloss'], label='训练集损失 (Training Loss)')
    plt.plot(evals_result['valid_1']['binary_logloss'], label='验证集损失 (Validation Loss)')
    plt.title('模型训练过程中的损失函数变化', fontproperties=font, fontsize=16)
    plt.xlabel('迭代次数 (Boosting Round)', fontproperties=font)
    plt.ylabel('对数损失 (LogLoss)', fontproperties=font)
    plt.legend(prop=font)
    plt.grid(True)
    plt.savefig(plot5_path); print(f"损失函数图已保存至: {plot5_path}"); plt.close()
    
    print("--- 可视化图表生成完毕 ---")

# --- Excel结果输出 ---
def save_results_to_excel(final_model, y_true_cv, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'output_2.1.1_evaluation_report.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        metrics_summary = pd.DataFrame({'Metric': ['Accuracy', 'AUC'], 'Mean Score': [np.mean(cv_accuracy), np.mean(cv_auc)],'Standard Deviation': [np.std(cv_accuracy), np.std(cv_auc)]})
        metrics_summary.to_excel(writer, sheet_name='Metrics Summary', index=False)
        report_dict = classification_report(y_true_cv, y_pred_cv, target_names=['工程修复', '自然恢复'], output_dict=True)
        pd.DataFrame(report_dict).transpose().to_excel(writer, sheet_name='Classification Report')
        feature_importance_df = pd.DataFrame({'Feature': final_model.feature_name_, 'Importance': final_model.feature_importances_}).sort_values(by='Importance', ascending=False)
        feature_importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
        cm = confusion_matrix(y_true_cv, y_pred_cv)
        pd.DataFrame(cm, index=['真实: 工程修复', '真实: 自然恢复'], columns=['预测: 工程修复', '预测: 自然恢复']).to_excel(writer, sheet_name='Confusion Matrix')
    print(f"评估报告已成功保存至: {excel_path}")


# --- 主函数 ---
if __name__ == '__main__':
    output_dir = 'output_v2.1.1_optimized'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_filepath = os.path.join(output_dir, 'output_2.1.1_log.txt')
    logger = Logger(log_filepath, terminal_on=True)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("=" * 60)
        print("     矿山修复模式智能分类模型 - v2.1.2 (Optuna + 损失图) 运行日志     ")
        print("=" * 60 + "\n")

        # 第1步：数据加载和预处理
        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            X = df_processed.drop('修复模式', axis=1)
            y = df_processed['修复模式']

            # 第2步：执行Optuna超参数搜索
            print("\n--- 开始执行Optuna超参数寻优 (100次试验) ---")
            study = optuna.create_study(direction='maximize')
            study.optimize(lambda trial: objective(trial, X, y), n_trials=100)
            
            print("\n--- Optuna超参数寻优完成 ---")
            print(f"✅ 找到的最佳准确率: {study.best_value:.4f}")
            print("✅ 找到的最佳参数组合:")
            best_params = study.best_params
            print(best_params)
            
            # 第3步：使用找到的最佳参数训练最终模型并评估
            print("\n--- 使用最佳参数训练并评估最终模型 ---")
            
            final_params = {
                'objective': 'binary',
                'random_state': 42,
                'verbose': -1,
                'n_estimators': 200,
                'learning_rate': 0.05,
            }
            best_scale_pos_weight = best_params.pop('scale_pos_weight')
            final_params.update(best_params)

            model = lgb.LGBMClassifier(**final_params, scale_pos_weight=best_scale_pos_weight)
            
            # 生成交叉验证报告 (这部分不变，仍在全数据集上进行评估)
            cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            y_pred_cv = cross_val_predict(model, X, y, cv=cv_strategy, n_jobs=-1)
            y_pred_proba_cv = cross_val_predict(model, X, y, cv=cv_strategy, method='predict_proba', n_jobs=-1)[:, 1]
            cv_accuracy = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
            cv_auc = cross_val_score(model, X, y, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)
            
            print("\n--- 最终模型的交叉验证评估报告 ---")
            print(f"交叉验证准确率 (Accuracy): {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
            print(f"交叉验证 AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")
            print(classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复']))
            
            # ======================================================================
            # 修改: 训练最终模型用于可视化，并记录损失
            # ======================================================================
            # 从全数据集中划分出一部分作为验证集，用于绘制损失曲线
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # 创建一个字典来存储训练历史
            evals_result = {}
            
            print("\n--- 训练最终模型并记录学习过程 ---")
            final_model = model.fit(X_train, y_train,
                                    eval_set=[(X_train, y_train), (X_val, y_val)],
                                    eval_metric='logloss', # 'logloss' 是二分类问题的常用损失函数
                                    callbacks=[lgb.record_evaluation(evals_result)])


            # 第4步: 生成可视化图表和Excel报告
            # 修改: 传入 evals_result
            visualize_results(final_model, X, y, y, y_pred_cv, y_pred_proba_cv, evals_result, output_dir)
            save_results_to_excel(final_model, y, y_pred_cv, cv_accuracy, cv_auc, output_dir)

        print("\n" + "=" * 60)
        print("                     ✅ 运行成功完成 ✅                     ")
        print("=" * 60)
    except Exception as e:
        sys.stdout = original_stdout
        print(f"\n发生严重错误: {e}")
        traceback.print_exc()
        logger.terminal_on = False
        sys.stdout = logger
        print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!! 发生错误 !!!!!!!!!!!!!!!!!!!!!!!!!")
        traceback.print_exc(file=sys.stdout)
    finally:
        sys.stdout = original_stdout
        if 'logger' in locals() and logger:
            logger.close()

    print(f"\n脚本运行完成。所有输出已保存至文件夹: '{output_dir}'")