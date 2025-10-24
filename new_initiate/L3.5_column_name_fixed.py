# =================================================================================
#  版本更新说明 (Version 3.5) - 适配用户最新列名
# =================================================================================
#  1. 修正特征工程:
#     - 根据用户提供的最新列名，将代码中的列引用更新为：
#       - '年均温度(°C)'
#       - '年降雨量/mm'
#     - 由于用户数据中不包含'高程'列，已移除相关的交互特征('高程_降水交互')。
#
#  (继承自 V3.4 的核心特性)
#  2. 新增特征工程: 继续使用'温降交互'和'植被_温度交互'。
#  3. 模型解释性: 继续使用 SHAP 进行深入的模型解释。
#  4. 自动化寻优: 继续使用 Optuna 寻找最佳参数。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import shap
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, train_test_split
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

    # ======================================================================
    # 修正: 根据用户提供的最新列名更新交互特征的创建
    # ======================================================================
    print("正在创建交互特征...")
    df_processed['温降交互'] = df_processed['年均温度(°C)'] * df_processed['年降雨量/mm']
    df_processed['植被_温度交互'] = df_processed['植被覆盖度'] * df_processed['年均温度(°C)']
    print("✅ 已成功创建 '温降交互', '植被_温度交互' 两个特征。")
    # ======================================================================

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

# --- 特征相关性分析 ---
def feature_correlation_analysis(df_processed, output_dir):
    print("\n--- 正在进行特征相关性分析 ---")
    df_numeric = df_processed.select_dtypes(include=np.number)
    corr = df_numeric.corr()
    corr_path = os.path.join(output_dir, 'feature_correlation_heatmap.png')
    plt.figure(figsize=(20, 16))
    sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
    plt.title("特征相关性热力图", fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout(); plt.savefig(corr_path); plt.close()
    print(f"✅ 特征相关性热力图已保存至: {corr_path}")

# --- Optuna优化目标函数 ---
def objective(trial, X, y):
    params = {
        'objective': 'binary', 'random_state': 42, 'verbose': -1,
        'n_estimators': 200, 'learning_rate': 0.05,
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
def visualize_results(final_model, X_for_shap, y_true_cv, y_pred_cv, y_pred_proba_cv, evals_result, output_dir):
    print("\n--- 开始生成并保存可视化和SHAP图表 ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}
    
    plot_cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plot_roc_path = os.path.join(output_dir, 'roc_curve.png')
    plot_fi_path = os.path.join(output_dir, 'feature_importance.png')
    plot_shap_bar_path = os.path.join(output_dir, 'shap_summary_bar.png')
    plot_shap_dot_path = os.path.join(output_dir, 'shap_summary_dot.png')
    plot_loss_path = os.path.join(output_dir, 'loss_curve.png')

    # 混淆矩阵
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix(y_true_cv, y_pred_cv), display_labels=['工程修复', '自然恢复'])
    disp.plot(ax=ax, cmap='Blues'); plt.title('混淆矩阵 (基于10折交叉验证)', fontproperties=font, fontsize=16)
    plt.savefig(plot_cm_path); print(f"混淆矩阵图已保存至: {plot_cm_path}"); plt.close()

    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true_cv, y_pred_proba_cv); auc = roc_auc_score(y_true_cv, y_pred_proba_cv)
    plt.figure(figsize=(8, 7)); plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--'); plt.xlabel('假正例率 (FPR)', fontproperties=font)
    plt.ylabel('真正例率 (TPR)', fontproperties=font); plt.title('ROC 曲线 (基于10折交叉验证)', fontproperties=font, fontsize=16)
    plt.legend(loc="lower right", prop=font); plt.grid(True)
    plt.savefig(plot_roc_path); print(f"ROC曲线图已保存至: {plot_roc_path}"); plt.close()

    # 特征重要性
    fig, ax = plt.subplots(figsize=(12, 10)); lgb.plot_importance(final_model, ax=ax, max_num_features=30, height=0.8)
    ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16); plt.tight_layout()
    plt.savefig(plot_fi_path); print(f"特征重要性图已保存至: {plot_fi_path}"); plt.close()

    # --- SHAP 可解释性分析 ---
    print("正在计算SHAP值...")
    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(X_for_shap)
    
    # SHAP条形图
    plt.figure()
    shap.summary_plot(shap_values, X_for_shap, plot_type="bar", show=False)
    plt.title('SHAP 特征重要性条形图', fontproperties=font, fontsize=16)
    plt.savefig(plot_shap_bar_path, bbox_inches='tight'); print(f"SHAP条形图已保存至: {plot_shap_bar_path}"); plt.close()

    # SHAP散点图
    plt.figure()
    shap.summary_plot(shap_values, X_for_shap, show=False)
    plt.title('SHAP 特征影响散点图', fontproperties=font, fontsize=16)
    plt.savefig(plot_shap_dot_path, bbox_inches='tight'); print(f"SHAP散点图已保存至: {plot_shap_dot_path}"); plt.close()

    # 损失函数曲线
    plt.figure(figsize=(10, 6))
    plt.plot(evals_result['training']['binary_logloss'], label='训练集损失 (Training Loss)')
    plt.plot(evals_result['valid_1']['binary_logloss'], label='验证集损失 (Validation Loss)')
    plt.title('模型训练过程中的损失函数变化', fontproperties=font, fontsize=16)
    plt.xlabel('迭代次数 (Boosting Round)', fontproperties=font); plt.ylabel('对数损失 (LogLoss)', fontproperties=font)
    plt.legend(prop=font); plt.grid(True)
    plt.savefig(plot_loss_path); print(f"损失函数图已保存至: {plot_loss_path}"); plt.close()
    
    print("--- 可视化图表生成完毕 ---")

# --- Excel结果输出 ---
def save_results_to_excel(final_model, y_true_cv, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'evaluation_report.xlsx')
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
    output_dir = 'output_v3.5_interaction_colnames_fixed'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_filepath = os.path.join(output_dir, 'run_log.txt')
    logger = Logger(log_filepath, terminal_on=True)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("=" * 60)
        print(" 矿山修复模式智能分类与解释模型 - v3.5 (列名适配版) ")
        print("=" * 60 + "\n")

        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            feature_correlation_analysis(df_processed, output_dir)
            
            X = df_processed.drop('修复模式', axis=1)
            y = df_processed['修复模式']

            print("\n--- 开始执行Optuna超参数寻优 (100次试验) ---")
            study = optuna.create_study(direction='maximize')
            study.optimize(lambda trial: objective(trial, X, y), n_trials=100)
            
            print("\n--- Optuna超参数寻优完成 ---")
            print(f"✅ 找到的最佳准确率: {study.best_value:.4f}")
            print("✅ 找到的最佳参数组合:")
            best_params = study.best_params
            print(best_params)
            
            print("\n--- 使用最佳参数进行10折交叉验证评估 ---")
            final_params = {
                'objective': 'binary', 'random_state': 42, 'verbose': -1,
                'n_estimators': 200, 'learning_rate': 0.05,
            }
            best_scale_pos_weight = best_params.pop('scale_pos_weight')
            final_params.update(best_params)

            model = lgb.LGBMClassifier(**final_params, scale_pos_weight=best_scale_pos_weight)
            
            cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            y_pred_cv = cross_val_predict(model, X, y, cv=cv_strategy, n_jobs=-1)
            y_pred_proba_cv = cross_val_predict(model, X, y, cv=cv_strategy, method='predict_proba', n_jobs=-1)[:, 1]
            cv_accuracy = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
            cv_auc = cross_val_score(model, X, y, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)
            
            print("\n--- 最终模型的交叉验证评估报告 ---")
            print(f"交叉验证准确率 (Accuracy): {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
            print(f"交叉验证 AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")
            print(classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复']))
            
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            evals_result = {}
            
            print("\n--- 训练最终模型并记录学习过程 (用于SHAP和损失图) ---")
            final_model = lgb.LGBMClassifier(**final_params, scale_pos_weight=best_scale_pos_weight)
            final_model.fit(X_train, y_train,
                            eval_set=[(X_train, y_train), (X_val, y_val)],
                            eval_metric='logloss',
                            callbacks=[lgb.record_evaluation(evals_result)])

            visualize_results(final_model, X, y, y_pred_cv, y_pred_proba_cv, evals_result, output_dir)
            save_results_to_excel(final_model, y, y_pred_cv, cv_accuracy, cv_auc, output_dir)

        print("\n" + "=" * 60)
        print("                     ✅ 运行成功完成 ✅                     ")
        print("=" * 60)
    except Exception as e:
        sys.stdout = original_stdout; print(f"\n发生严重错误: {e}"); traceback.print_exc()
        logger.terminal_on = False; sys.stdout = logger
        print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!! 发生错误 !!!!!!!!!!!!!!!!!!!!!!!!!")
        traceback.print_exc(file=sys.stdout)
    finally:
        sys.stdout = original_stdout
        if 'logger' in locals() and logger:
            logger.close()

    print(f"\n脚本运行完成。所有输出已保存至文件夹: '{output_dir}'")