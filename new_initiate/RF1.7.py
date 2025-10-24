# =================================================================================
#  版本更新说明 (Random Forest Version based on v1.7)
# =================================================================================
#  1. 模型替换:
#     - 核心模型由 LightGBM 替换为 scikit-learn 的 RandomForestClassifier。
#     - 用于与 L1.7 版本的 LightGBM 模型进行性能对比。
#
#  2. 核心功能保留 (与 v1.7 一致):
#     - 引入10折交叉验证 (StratifiedKFold) 以获得稳健的性能评估。
#     - 评估逻辑重构，使用 cross_val_predict 获取整体性能指标。
#     - 在所有数据上训练最终模型，用于生成特征重要性和学习曲线。
#
#  3. 可视化和输出调整:
#     - 特征重要性图的绘制方法已根据 scikit-learn 的接口进行调整。
#     - 所有输出将保存到新的 "output_RF_v1.7" 文件夹中，以便区分。
# =================================================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, accuracy_score, roc_curve, confusion_matrix
import warnings
import sys
import os
import traceback

# --- 忽略警告信息 ---
warnings.filterwarnings('ignore')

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
        print("\n前5行数据预览:"); print(df.head())
        print("\n数据信息概览:"); df.info(verbose=False)
        print(f"内存使用: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        return df
    except Exception as e:
        print(f"错误：读取文件时发生: {e}")
        return None

# --- 数据预处理 (与v1.7完全相同) ---
def preprocess_data(df):
    print("\n--- 开始数据预处理 ---")
    df_processed = df.copy()
    df_processed.columns = df_processed.columns.str.strip()
    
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
        if df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)
            print(f"已使用众数 '{mode_val}' 填充 '{col}' 列的缺失值。")
    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, prefix=categorical_cols)
    print("已对 '土壤类型' 和 '矿种' 进行One-Hot编码。")

    feature_cols = [col for col in df_processed.columns if col != '修复模式']
    numeric_features = df_processed[feature_cols].select_dtypes(include=np.number).columns.tolist()
    
    for col in numeric_features:
        if df_processed[col].isnull().any():
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"已使用中位数 '{median_val:.4f}' 填充数值特征 '{col}' 的缺失值。")

    print("--- 数据预处理完成 ---\n")
    return df_processed, target_encoder

# --- 交叉验证与最终模型训练 ---
def perform_cv_and_train(df_processed):
    X = df_processed.drop('修复模式', axis=1)
    y = df_processed['修复模式']
    
    # 随机森林模型参数
    params = {'n_estimators': 200, 'random_state': 42, 'n_jobs': -1, 'oob_score': True}
    
    original_stdout = sys.stdout
    sys.stdout = sys.__stdout__; print("\n--- 模型参数 ---"); print(params); print("-" * 20); sys.stdout = original_stdout
    print("\n--- 模型参数 ---"); print(params); print("-" * 20)

    model = RandomForestClassifier(**params)
    
    # --- 执行10折交叉验证 ---
    print("\n--- 开始执行10折交叉验证 ---")
    cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # 计算交叉验证分数
    cv_accuracy = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
    cv_auc = cross_val_score(model, X, y, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)
    
    print("--- 交叉验证评估报告 ---")
    print(f"交叉验证准确率 (Accuracy): {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
    print(f"交叉验证 AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")

    # 获取交叉验证的预测结果
    print("\n正在生成交叉验证的预测结果...")
    y_pred_cv = cross_val_predict(model, X, y, cv=cv_strategy, n_jobs=-1)
    y_pred_proba_cv = cross_val_predict(model, X, y, cv=cv_strategy, method='predict_proba', n_jobs=-1)[:, 1]
    
    print("\n分类报告 (基于10折交叉验证预测):")
    print(classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复']))

    # --- 训练最终模型 ---
    print("\n--- 在所有数据上训练最终模型 ---")
    final_model = RandomForestClassifier(**params)
    final_model.fit(X, y)
    print(f"袋外分数 (OOB Score) on final model: {final_model.oob_score_:.4f}")
    print("--- 最终模型训练完成 ---\n")
    
    return final_model, X, y, y_pred_cv, y_pred_proba_cv, cv_accuracy, cv_auc

# --- 可视化 ---
def visualize_results(final_model, X, y, y_true_cv, y_pred_proba_cv, output_dir):
    print("\n--- 开始生成并保存可视化图表 ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}

    # --- 1. 学习曲线 (使用最终模型) ---
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=final_model, X=X, y=y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
    )
    train_mean = np.mean(train_scores, axis=1); test_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分')
    plt.plot(train_sizes, test_mean, 'o-', color='red', label='交叉验证得分')
    plt.title('学习曲线 (Learning Curve) - 随机森林', fontproperties=font, fontsize=16)
    plt.xlabel('训练样本数量', fontproperties=font); plt.ylabel('准确率 (Accuracy)', fontproperties=font)
    plt.legend(loc='best', prop=font); plt.grid(True)
    plot1_path = os.path.join(output_dir, 'output_rf_1.7_learning_curve.png')
    plt.savefig(plot1_path); print(f"学习曲线图已保存至: {plot1_path}"); plt.close()

    # --- 2. ROC曲线 (基于交叉验证预测) ---
    fpr, tpr, _ = roc_curve(y_true_cv, y_pred_proba_cv)
    auc = roc_auc_score(y_true_cv, y_pred_proba_cv)
    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (交叉验证 AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (False Positive Rate)', fontproperties=font)
    plt.ylabel('真正例率 (True Positive Rate)', fontproperties=font)
    plt.title('ROC 曲线 (基于10折交叉验证) - 随机森林', fontproperties=font, fontsize=16)
    plt.legend(loc="lower right", prop=font); plt.grid(True)
    plot2_path = os.path.join(output_dir, 'output_rf_1.7_roc_curve.png')
    plt.savefig(plot2_path); print(f"ROC曲线图已保存至: {plot2_path}"); plt.close()

    # --- 3. 特征重要性 (使用最终模型) - [代码已修改以适配随机森林] ---
    importances = final_model.feature_importances_
    feature_names = X.columns
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(12, 10))
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df.head(30), palette='viridis')
    plt.title('特征重要性排序 (Top 30) - 随机森林', fontproperties=font, fontsize=16)
    plt.xlabel('特征重要性', fontproperties=font)
    plt.ylabel('特征', fontproperties=font)
    plt.tight_layout()
    plot3_path = os.path.join(output_dir, 'output_rf_1.7_feature_importance.png')
    plt.savefig(plot3_path); print(f"特征重要性图已保存至: {plot3_path}"); plt.close()

    # --- 4. 混淆矩阵 (基于交叉验证预测) ---
    y_pred_cv = (y_pred_proba_cv > 0.5).astype(int)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix(y_true_cv, y_pred_cv), display_labels=['工程修复', '自然恢复'])
    disp.plot(ax=ax, cmap='Blues')
    ax.set_title('混淆矩阵 (基于10折交叉验证) - 随机森林', fontproperties=font, fontsize=16)
    ax.set_xlabel('预测标签', fontproperties=font); ax.set_ylabel('真实标签', fontproperties=font)
    for labels in ax.get_xticklabels(): labels.set_fontproperties(font)
    for labels in ax.get_yticklabels(): labels.set_fontproperties(font)
    plot4_path = os.path.join(output_dir, 'output_rf_1.7_confusion_matrix.png')
    plt.savefig(plot4_path); print(f"混淆矩阵图已保存至: {plot4_path}"); plt.close()
    
    print("--- 可视化图表生成完毕 ---")

# --- Excel报告保存 ---
def save_results_to_excel(final_model, X, y_true_cv, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'output_rf_1.7_evaluation_report.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        metrics_summary = pd.DataFrame({
            'Metric': ['Accuracy', 'AUC'],
            'Mean Score': [np.mean(cv_accuracy), np.mean(cv_auc)],
            'Standard Deviation': [np.std(cv_accuracy), np.std(cv_auc)]
        })
        metrics_summary.to_excel(writer, sheet_name='Metrics Summary', index=False)
        report_dict = classification_report(y_true_cv, y_pred_cv, target_names=['工程修复', '自然恢复'], output_dict=True)
        pd.DataFrame(report_dict).transpose().to_excel(writer, sheet_name='Classification Report')
        # [代码已修改以适配随机森林]
        feature_importance_df = pd.DataFrame({
            'Feature': final_model.feature_names_in_, 
            'Importance': final_model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        feature_importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
        cm = confusion_matrix(y_true_cv, y_pred_cv)
        pd.DataFrame(cm, index=['真实: 工程修复', '真实: 自然恢复'], columns=['预测: 工程修复', '预测: 自然恢复']).to_excel(writer, sheet_name='Confusion Matrix')
    print(f"评估报告已成功保存至: {excel_path}")

# --- 主函数 ---
if __name__ == '__main__':
    # 修改输出文件夹名称
    output_dir = 'output_RF_v1.7'
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    # 修改日志文件名称
    log_filepath = os.path.join(output_dir, 'output_rf_1.7.txt')
    
    original_stdout = sys.stdout 
    logger = Logger(log_filepath, terminal_on=False)
    sys.stdout = logger
    try:
        print("="*64); print("        矿山修复模式智能分类模型 - v1.7 (随机森林版) 运行日志       "); print("="*64 + "\n")
        filepath = 'train_all_points.xlsx' 
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            logger.terminal_on = True # 在模型训练阶段，将输出同时打印到控制台
            final_model, X, y, y_pred_cv, y_pred_proba_cv, cv_acc, cv_auc = perform_cv_and_train(df_processed)
            logger.terminal_on = False # 在结果保存阶段，只输出到日志文件
            visualize_results(final_model, X, y, y, y_pred_proba_cv, output_dir)
            save_results_to_excel(final_model, X, y, y_pred_cv, cv_acc, cv_auc, output_dir)
        print("\n" + "="*64); print("                         运行成功完成                      "); print("="*64)
    except Exception as e:
        sys.stdout = original_stdout; print(f"\n发生严重错误: {e}"); traceback.print_exc()
        logger.terminal_on = False; sys.stdout = logger
        print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!! 发生错误 !!!!!!!!!!!!!!!!!!!!!!!!!"); traceback.print_exc(file=sys.stdout); print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    finally:
        sys.stdout = original_stdout
        logger.close()
    print(f"\n脚本运行完成。所有输出已保存至文件夹: '{output_dir}'")