# =================================================================================
#  版本: LightGBM 极简核心框架
# =================================================================================
#  - 遵照指示，移除了所有非必要模块和流程：
#    - 移除了数据预处理 (如缺失值填充、特征移除)。
#    - 移除了坡度/坡向转换。
#    - 移除了交叉验证，改用简单的训练集/测试集划分。
#    - 使用 LightGBM 的默认超参数。
#
#  - 核心流程:
#    1. 加载数据。
#    2. 执行最基础的编码 (目标变量和类别特征)。
#    3. 划分训练集和测试集。
#    4. 使用默认参数训练模型。
#    5. 在测试集上评估并生成可视化图表和报告。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split # 替换 KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, roc_curve, confusion_matrix, accuracy_score
import warnings
import sys
import os
import traceback

# --- 忽略警告信息 ---
warnings.filterwarnings('ignore')

# --- Matplotlib 全局设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- 日志类 (保持不变) ---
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

# --- 数据加载 (保持不变) ---
def load_data(filepath):
    try:
        df = pd.read_excel(filepath)
        print("Excel 文件加载成功！")
        print(f"数据维度: {df.shape}")
        # 简单填充NaN以防模型报错，这是最基本的要求
        df.fillna(0, inplace=True)
        print("已将所有缺失值(NaN)简单填充为0，以确保模型能运行。")
        return df
    except Exception as e:
        print(f"错误：读取文件时发生: {e}")
        return None

# --- 极简数据处理 ---
def minimal_preprocess_data(df):
    print("\n--- 开始极简数据处理 ---")
    df_processed = df.copy()
    df_processed.columns = df_processed.columns.str.strip()

    # 1. 目标变量编码 (必需)
    target_encoder = LabelEncoder()
    df_processed['修复模式'] = target_encoder.fit_transform(df_processed['修复模式'])
    print(f"目标变量 '修复模式' 编码映射: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

    # 2. 类别特征One-Hot编码 (必需)
    categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_cols:
        df_processed = pd.get_dummies(df_processed, columns=categorical_cols, prefix=categorical_cols)
        print(f"已对类别特征 {categorical_cols} 进行One-Hot编码。")
    else:
        print("未发现需要编码的类别特征。")
    
    print("--- 极简数据处理完成 ---\n")
    return df_processed, target_encoder

# --- 模型训练与评估 (基于训练/测试集划分) ---
def train_and_evaluate(df_processed):
    X = df_processed.drop('修复模式', axis=1)
    y = df_processed['修复模式']

    # 划分训练集和测试集 (80% 训练, 20% 测试)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"数据已划分为: {X_train.shape[0]} 个训练样本, {X_test.shape[0]} 个测试样本。")

    # 使用默认超参数初始化模型
    print("\n--- 使用LightGBM默认参数进行训练 ---")
    model = lgb.LGBMClassifier(random_state=42)
    
    # 记录训练过程中的损失，用于后续绘图
    evals_result = {}
    model.fit(X_train, y_train,
              eval_set=[(X_train, y_train), (X_test, y_test)],
              eval_metric='logloss',
              callbacks=[lgb.record_evaluation(evals_result)])
    print("--- 模型训练完成 ---\n")

    # 在测试集上进行预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # 评估模型性能
    print("--- 测试集评估报告 ---")
    print(classification_report(y_test, y_pred, target_names=['工程修复', '自然恢复']))
    
    return model, X_train, y_train, X_test, y_test, y_pred, y_pred_proba, evals_result


# --- 可视化 (基于测试集) ---
def visualize_results(model, X_test, y_test, y_pred, y_pred_proba, evals_result, output_dir):
    print("\n--- 开始生成并保存可视化图表 (基于测试集) ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}

    plot1_path = os.path.join(output_dir, 'roc_curve.png')
    plot2_path = os.path.join(output_dir, 'feature_importance.png')
    plot3_path = os.path.join(output_dir, 'confusion_matrix.png')
    plot4_path = os.path.join(output_dir, 'loss_curve.png')

    # ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba); auc = roc_auc_score(y_test, y_pred_proba)
    plt.figure(figsize=(8, 7)); plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.2f})'); plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--'); plt.xlabel('假正例率 (FPR)', fontproperties=font); plt.ylabel('真正例率 (TPR)', fontproperties=font); plt.title('ROC 曲线 (测试集)', fontproperties=font, fontsize=16); plt.legend(loc="lower right", prop=font); plt.grid(True)
    plt.savefig(plot1_path); print(f"ROC曲线图已保存至: {plot1_path}"); plt.close()

    # 特征重要性
    fig, ax = plt.subplots(figsize=(12, 10)); lgb.plot_importance(model, ax=ax, max_num_features=30, height=0.8); ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16); plt.tight_layout()
    plt.savefig(plot2_path); print(f"特征重要性图已保存至: {plot2_path}"); plt.close()

    # 混淆矩阵
    fig, ax = plt.subplots(figsize=(8, 7)); disp = ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=['工程修复', '自然恢复']); disp.plot(ax=ax, cmap='Blues'); plt.title('混淆矩阵 (测试集)', fontproperties=font, fontsize=16)
    plt.savefig(plot3_path); print(f"混淆矩阵图已保存至: {plot3_path}"); plt.close()
    
    # 损失函数曲线
    plt.figure(figsize=(10, 6))
    plt.plot(evals_result['training']['binary_logloss'], label='训练集损失')
    plt.plot(evals_result['valid_1']['binary_logloss'], label='测试集损失')
    plt.title('模型训练过程中的损失函数变化', fontproperties=font, fontsize=16)
    plt.xlabel('迭代次数', fontproperties=font); plt.ylabel('对数损失 (LogLoss)', fontproperties=font)
    plt.legend(prop=font); plt.grid(True)
    plt.savefig(plot4_path); print(f"损失函数图已保存至: {plot4_path}"); plt.close()

    print("--- 可视化图表生成完毕 ---")


# --- Excel结果输出 (基于测试集) ---
def save_results_to_excel(model, y_test, y_pred, y_pred_proba, output_dir):
    print("\n--- 开始将结果保存到Excel文件 (基于测试集) ---")
    excel_path = os.path.join(output_dir, 'evaluation_report.xlsx')
    
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        metrics_summary = pd.DataFrame({'Metric': ['Accuracy', 'AUC'], 'Score': [accuracy, auc]})
        metrics_summary.to_excel(writer, sheet_name='Metrics Summary', index=False)
        
        report_dict = classification_report(y_test, y_pred, target_names=['工程修复', '自然恢复'], output_dict=True)
        pd.DataFrame(report_dict).transpose().to_excel(writer, sheet_name='Classification Report')
        
        feature_importance_df = pd.DataFrame({'Feature': model.feature_name_, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)
        feature_importance_df.to_excel(writer, sheet_name='Feature Importance', index=False)
        
        cm = confusion_matrix(y_test, y_pred)
        pd.DataFrame(cm, index=['真实: 工程修复', '真实: 自然恢复'], columns=['预测: 工程修复', '预测: 自然恢复']).to_excel(writer, sheet_name='Confusion Matrix')
        
    print(f"评估报告已成功保存至: {excel_path}")


# --- 主函数 ---
if __name__ == '__main__':
    output_dir = 'output_minimal'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_filepath = os.path.join(output_dir, 'log.txt')
    logger = Logger(log_filepath, terminal_on=True)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("=" * 60)
        print("           LightGBM 极简核心框架 运行日志       ")
        print("=" * 60 + "\n")

        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = minimal_preprocess_data(df)
            
            model, X_train, y_train, X_test, y_test, y_pred, y_pred_proba, evals_result = train_and_evaluate(df_processed)
            
            visualize_results(model, X_test, y_test, y_pred, y_pred_proba, evals_result, output_dir)
            
            save_results_to_excel(model, y_test, y_pred, y_pred_proba, output_dir)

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