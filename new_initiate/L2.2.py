# =================================================================================
#  版本更新说明 (Version 2.2) - SHAP可解释性分析版
# =================================================================================
#  1. 引入SHAP可解释性分析 (核心升级):
#     - 新增 'shap' 库依赖 (需 pip install shap)。
#     - 创建了一个全新的 'analyze_with_shap' 函数，用于在最终模型训练后
#       进行深度可解释性分析。
#
#  2. 新增SHAP可视化图表:
#     - 自动生成并保存SHAP全局特征重要性图 (Summary Plot)，提供比
#       LGBM自带重要性更可靠的特征排序。
#     - 自动为最重要的4个特征生成并保存SHAP依赖图 (Dependence Plot)，
#       用于分析单一特征如何影响模型的预测输出。
#
#  3. 继承V2.1.1的最佳实践:
#     - 继续使用Optuna找到的最佳参数进行最终模型训练。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import shap  # 核心修改: 引入SHAP库
from sklearn.model_selection import learning_curve, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, roc_curve, confusion_matrix
import warnings
import sys
import os
import traceback

# --- 忽略警告信息 ---
warnings.filterwarnings('ignore')

# --- Matplotlib 全局设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# --- 日志类 (与之前版本相同) ---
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

# --- 数据加载与预处理 (与之前版本相同) ---
def load_data(filepath):
    try:
        df = pd.read_excel(filepath)
        print("Excel 文件加载成功！")
        print(f"数据维度: {df.shape}")
        return df
    except Exception as e:
        print(f"错误：读取文件时发生: {e}")
        return None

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

# --- 核心修改: 新增SHAP分析函数 ---
def analyze_with_shap(model, X, output_dir):
    print("\n--- 开始执行SHAP可解释性分析 ---")
    
    # 1. 创建解释器
    # 对于LightGBM等树模型，使用TreeExplainer效率最高
    explainer = shap.TreeExplainer(model)
    
    # 2. 计算SHAP值
    # 这会为数据集中的每一个样本的每一个特征计算一个SHAP值
    shap_values = explainer.shap_values(X)
    
    # SHAP值为一个列表，[0]对应负类，[1]对应正类。我们关心对正类（自然恢复）的预测
    shap_values_for_positive_class = shap_values[1]

    # 3. 生成并保存SHAP全局特征重要性图 (Summary Plot)
    plt.figure()
    shap.summary_plot(shap_values_for_positive_class, X, plot_type="bar", show=False)
    plt.title("SHAP 全局特征重要性", fontsize=16)
    shap_summary_path = os.path.join(output_dir, "output_2.2_shap_summary.png")
    plt.savefig(shap_summary_path, bbox_inches='tight')
    plt.close()
    print(f"✅ SHAP全局特征重要性图已保存至: {shap_summary_path}")

    # 4. 生成并保存最重要的几个特征的依赖图 (Dependence Plot)
    # 首先，计算全局重要性的绝对平均值来排序
    mean_abs_shap = np.abs(shap_values_for_positive_class).mean(axis=0)
    feature_importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': mean_abs_shap
    }).sort_values('importance', ascending=False)
    
    # 自动为最重要的前4个特征绘制依赖图
    top_features = feature_importance_df['feature'].head(4).tolist()
    print(f"正在为最重要的4个特征绘制依赖图: {top_features}")
    
    for feature in top_features:
        plt.figure()
        shap.dependence_plot(feature, shap_values_for_positive_class, X, interaction_index="auto", show=False)
        plt.title(f"SHAP依赖图: {feature}", fontsize=16)
        shap_dependence_path = os.path.join(output_dir, f"output_2.2_shap_dependence_{feature}.png")
        plt.savefig(shap_dependence_path, bbox_inches='tight')
        plt.close()
        print(f"✅ SHAP依赖图 ({feature}) 已保存至: {shap_dependence_path}")
        
    print("--- SHAP分析完成 ---")


# --- 可视化与Excel报告函数 (与之前版本相同) ---
def visualize_results(final_model, X, y, y_true_cv, y_pred_cv, y_pred_proba_cv, output_dir):
    print("\n--- 开始生成并保存常规可视化图表 ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}
    plot1_path = os.path.join(output_dir, 'output_2.2_learning_curve.png')
    plot2_path = os.path.join(output_dir, 'output_2.2_roc_curve.png')
    plot3_path = os.path.join(output_dir, 'output_2.2_lgbm_feature_importance.png')
    plot4_path = os.path.join(output_dir, 'output_2.2_confusion_matrix.png')
    train_sizes, train_scores, test_scores = learning_curve(estimator=final_model, X=X, y=y, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy')
    train_mean = np.mean(train_scores, axis=1); test_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(10, 6)); plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分'); plt.plot(train_sizes, test_mean, 'o-', color='red', label='交叉验证得分'); plt.title('学习曲线 (Learning Curve)', fontproperties=font, fontsize=16); plt.xlabel('训练样本数量', fontproperties=font); plt.ylabel('准确率 (Accuracy)', fontproperties=font); plt.legend(loc='best', prop=font); plt.grid(True)
    plt.savefig(plot1_path); print(f"学习曲线图已保存至: {plot1_path}"); plt.close()
    fpr, tpr, _ = roc_curve(y_true_cv, y_pred_proba_cv); auc = roc_auc_score(y_true_cv, y_pred_proba_cv)
    plt.figure(figsize=(8, 7)); plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.2f})'); plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--'); plt.xlabel('假正例率 (FPR)', fontproperties=font); plt.ylabel('真正例率 (TPR)', fontproperties=font); plt.title('ROC 曲线 (基于10折交叉验证)', fontproperties=font, fontsize=16); plt.legend(loc="lower right", prop=font); plt.grid(True)
    plt.savefig(plot2_path); print(f"ROC曲线图已保存至: {plot2_path}"); plt.close()
    fig, ax = plt.subplots(figsize=(12, 10)); lgb.plot_importance(final_model, ax=ax, max_num_features=30, height=0.8); ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16); plt.tight_layout()
    plt.savefig(plot3_path); print(f"LGBM特征重要性图已保存至: {plot3_path}"); plt.close()
    fig, ax = plt.subplots(figsize=(8, 7)); disp = ConfusionMatrixDisplay(confusion_matrix(y_true_cv, y_pred_cv), display_labels=['工程修复', '自然恢复']); disp.plot(ax=ax, cmap='Blues'); plt.title('混淆矩阵 (基于10折交叉验证)', fontproperties=font, fontsize=16)
    plt.savefig(plot4_path); print(f"混淆矩阵图已保存至: {plot4_path}"); plt.close()
    print("--- 常规可视化图表生成完毕 ---")

def save_results_to_excel(final_model, y_true_cv, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'output_2.2_evaluation_report.xlsx')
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
    output_dir = 'output_v2.2_shap_analysis'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_filepath = os.path.join(output_dir, 'output_2.2_log.txt')
    logger = Logger(log_filepath, terminal_on=True)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("=" * 60)
        print("   矿山修复模式智能分类模型 - v2.2 (SHAP可解释性分析版) 运行日志  ")
        print("=" * 60 + "\n")

        # 第1步：数据加载和预处理
        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            X = df_processed.drop('修复模式', axis=1)
            y = df_processed['修复模式']

            # 第2步：使用从Optuna寻优得到的最佳参数
            # 注意: 每次运行Optuna结果可能略有不同，这里使用V2.1.1找到的参数作为最终参数
            print("\n--- 使用V2.1.1寻优得到的最佳参数 ---")
            best_params = {
                'num_leaves': 26, 
                'max_depth': 7, 
                'reg_alpha': 0.4659, 
                'reg_lambda': 2.0557,
            }
            best_scale_pos_weight = 1.7358
            print({**best_params, 'scale_pos_weight': best_scale_pos_weight})
            
            # 第3步：使用最佳参数训练并评估最终模型
            print("\n--- 使用最佳参数训练并评估最终模型 ---")
            
            final_params = {
                'objective': 'binary',
                'random_state': 42,
                'verbose': -1,
                'n_estimators': 200,
                'learning_rate': 0.05,
            }
            final_params.update(best_params)

            model = lgb.LGBMClassifier(**final_params, scale_pos_weight=best_scale_pos_weight)
            
            # 生成交叉验证报告
            cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            y_pred_cv = cross_val_predict(model, X, y, cv=cv_strategy, n_jobs=-1)
            y_pred_proba_cv = cross_val_predict(model, X, y, cv=cv_strategy, method='predict_proba', n_jobs=-1)[:, 1]
            cv_accuracy = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
            cv_auc = cross_val_score(model, X, y, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)
            
            print("\n--- 最终模型的交叉验证评估报告 ---")
            print(f"交叉验证准确率 (Accuracy): {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
            print(f"交叉验证 AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")
            print(classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复']))
            
            # 训练最终模型用于可视化和SHAP分析
            final_model = model.fit(X, y)

            # 第4步: 生成常规可视化图表和Excel报告
            visualize_results(final_model, X, y, y, y_pred_cv, y_pred_proba_cv, output_dir)
            save_results_to_excel(final_model, y, y_pred_cv, cv_accuracy, cv_auc, output_dir)
            
            # 第5步: 核心修改 - 执行SHAP分析
            analyze_with_shap(final_model, X, output_dir)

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