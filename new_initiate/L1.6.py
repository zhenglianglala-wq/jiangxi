# =================================================================================
#  版本更新说明 (Version 1.6)
# =================================================================================
#  1. 彻底解决中文乱码问题 (核心修复):
#     - 采纳并整合了用户提供的 L_classification_V6.3.py 中的可视化方法。
#     - 弃用不稳定的 plt.rcParams 全局设置，改为在每个绘图函数中定义一个
#       明确的 'font' 字典，并在每个文本元素（如title, label）中通过
#       `fontproperties` 参数强制应用该字体，确保中文在任何环境下都能正确显示。
#
#  2. 保持高级功能:
#     - 沿用 1.4 版本中引入的学习曲线、ROC曲线和Excel报告生成等高级功能。
#
#  3. 更新输出文件夹:
#     - 所有输出将保存到新的 "output_v1.6" 文件夹中。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, accuracy_score, roc_curve, confusion_matrix
import warnings
import sys
import os
import traceback

# --- 忽略警告信息 ---
warnings.filterwarnings('ignore')

# --- Matplotlib 全局设置 (仅保留负号修复) ---
plt.rcParams['axes.unicode_minus'] = False     # 解决保存图像是负号'-'显示为方块的问题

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

# --- 数据预处理 ---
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

# --- 模型训练与评估 ---
def train_and_evaluate(df_processed):
    X = df_processed.drop('修复模式', axis=1)
    y = df_processed['修复模式']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"数据集划分完成: 训练集 {X_train.shape[0]} 条, 测试集 {X_test.shape[0]} 条。")

    params = {'objective': 'binary', 'random_state': 42, 'n_estimators': 200, 'learning_rate': 0.05, 'num_leaves': 31, 'verbose': -1}
    
    original_stdout = sys.stdout
    sys.stdout = sys.__stdout__; print("\n--- 模型参数 ---"); print(params); print("-" * 20); sys.stdout = original_stdout
    print("\n--- 模型参数 ---"); print(params); print("-" * 20)

    lgbm = lgb.LGBMClassifier(**params)

    print("\n--- 开始训练LightGBM模型 (进度将显示在终端) ---")
    lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric=['binary_logloss', 'auc'], callbacks=[lgb.early_stopping(10, verbose=True)])
    print("--- 模型训练完成 ---\n")

    y_pred = lgbm.predict(X_test)
    y_pred_proba = lgbm.predict_proba(X_test)[:, 1]

    print("--- 模型评估报告 ---")
    print(f"测试集准确率 (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
    print(f"测试集AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print("\n分类报告 (Classification Report):")
    print(classification_report(y_test, y_pred, target_names=['工程修复', '自然恢复']))
    
    return lgbm, X, y, X_test, y_test

# --- 可视化 (已修复中文显示) ---
def visualize_results(model, X, y, X_test, y_test, output_dir):
    print("\n--- 开始生成并保存可视化图表 ---")
    
    # 定义中文字体属性
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}

    # --- 1. 学习曲线 ---
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=model, X=X, y=y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
    )
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分')
    plt.plot(train_sizes, test_mean, 'o-', color='red', label='交叉验证得分')
    plt.title('学习曲线 (Learning Curve)', fontproperties=font, fontsize=16)
    plt.xlabel('训练样本数量', fontproperties=font)
    plt.ylabel('准确率 (Accuracy)', fontproperties=font)
    plt.legend(loc='best', prop=font)
    plt.grid(True)
    plot1_path = os.path.join(output_dir, 'output_1.6_learning_curve.png')
    plt.savefig(plot1_path)
    print(f"学习曲线图已保存至: {plot1_path}")
    plt.close()

    # --- 2. ROC曲线 ---
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (面积 = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (False Positive Rate)', fontproperties=font)
    plt.ylabel('真正例率 (True Positive Rate)', fontproperties=font)
    plt.title('ROC 曲线', fontproperties=font, fontsize=16)
    plt.legend(loc="lower right", prop=font)
    plt.grid(True)
    plot2_path = os.path.join(output_dir, 'output_1.6_roc_curve.png')
    plt.savefig(plot2_path)
    print(f"ROC曲线图已保存至: {plot2_path}")
    plt.close()

    # --- 3. 特征重要性 ---
    fig, ax = plt.subplots(figsize=(12, 10))
    lgb.plot_importance(model, ax=ax, max_num_features=30, height=0.8, title='特征重要性排序 (Top 30)')
    # 更新标题和标签的字体
    ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16)
    ax.set_xlabel('特征重要性', fontproperties=font)
    ax.set_ylabel('特征', fontproperties=font)
    for label in ax.get_yticklabels():
        label.set_fontproperties(font)
    plt.tight_layout()
    plot3_path = os.path.join(output_dir, 'output_1.6_feature_importance.png')
    plt.savefig(plot3_path)
    print(f"特征重要性图已保存至: {plot3_path}")
    plt.close()

    # --- 4. 混淆矩阵 ---
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=['工程修复', '自然恢复'], cmap='Blues', ax=ax
    )
    ax.set_title('混淆矩阵', fontproperties=font, fontsize=16)
    # 更新坐标轴标签字体
    ax.set_xlabel('预测标签', fontproperties=font)
    ax.set_ylabel('真实标签', fontproperties=font)
    # 更新刻度标签字体
    for labels in disp.ax_.get_xticklabels():
        labels.set_fontproperties(font)
    for labels in disp.ax_.get_yticklabels():
        labels.set_fontproperties(font)

    plot4_path = os.path.join(output_dir, 'output_1.6_confusion_matrix.png')
    plt.savefig(plot4_path)
    print(f"混淆矩阵图已保存至: {plot4_path}")
    plt.close()
    
    print("--- 可视化图表生成完毕 ---")

# --- Excel报告保存 ---
def save_results_to_excel(model, X_test, y_test, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'output_1.6_evaluation_report.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        metrics_summary = pd.DataFrame({'Metric': ['Accuracy', 'AUC'],'Score': [accuracy_score(y_test, y_pred), roc_auc_score(y_test, y_pred_proba)]})
        metrics_summary.to_excel(writer, sheet_name='Metrics Summary', index=False)
        report_dict = classification_report(y_test, y_pred, target_names=['工程修复', '自然恢复'], output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose()
        report_df.to_excel(writer, sheet_name='Classification Report')
        feature_importance_df = pd.DataFrame({'Feature': model.feature_name_, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)
        feature_importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=['真实: 工程修复', '真实: 自然恢复'], columns=['预测: 工程修复', '预测: 自然恢复'])
        cm_df.to_excel(writer, sheet_name='Confusion Matrix')
    print(f"评估报告已成功保存至: {excel_path}")

# --- 主函数 ---
if __name__ == '__main__':
    output_dir = 'output_v1.6'
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    log_filepath = os.path.join(output_dir, 'output1.6.txt')
    original_stdout = sys.stdout 
    logger = Logger(log_filepath, terminal_on=False)
    sys.stdout = logger
    try:
        print("="*58); print("           矿山修复模式智能分类模型 - v1.6 运行日志         "); print("="*58 + "\n")
        filepath = 'train_all_points.xlsx' 
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            logger.terminal_on = True
            model, X, y, X_test, y_test = train_and_evaluate(df_processed)
            logger.terminal_on = False
            visualize_results(model, X, y, X_test, y_test, output_dir)
            save_results_to_excel(model, X_test, y_test, output_dir)
        print("\n" + "="*58); print("                         运行成功完成                      "); print("="*58)
    except Exception as e:
        sys.stdout = original_stdout; print(f"\n发生严重错误: {e}"); traceback.print_exc()
        logger.terminal_on = False; sys.stdout = logger
        print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!! 发生错误 !!!!!!!!!!!!!!!!!!!!!!!!!"); traceback.print_exc(file=sys.stdout); print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    finally:
        sys.stdout = original_stdout
        logger.close()
    print(f"\n脚本运行完成。所有输出已保存至文件夹: '{output_dir}'")