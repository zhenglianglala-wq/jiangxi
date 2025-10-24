# =================================================================================
#  版本更新说明 (Version 1.0)
# =================================================================================
#  1. 引入输出重定向功能:
#     - 所有的控制台打印信息 (print statements) 现在都会被自动保存到
#       一个名为 "output1.0.txt" 的文本文件中。
#     - 这包括数据加载信息、预处理步骤、模型评估报告等。
#
#  2. 图表保存功能:
#     - 所有生成的可视化图表（训练过程、特征重要性、混淆矩阵）将不再弹出显示，
#       而是自动保存为独立的 .png 图像文件。
#     - 同时，在 "output1.0.txt" 日志文件中会记录下每个图表保存的文件名，
#       方便您查阅和在报告中引用。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, accuracy_score
import warnings
import sys # 引入sys模块用于输出重定向

# --- 忽略警告信息，保持输出整洁 ---
warnings.filterwarnings('ignore')

# --- 设置Matplotlib支持中文显示 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 'SimHei' 是黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号'-'显示为方块的问题

# --- 1. 数据加载与初步探索 ---
def load_data(filepath):
    """
    从 .xlsx Excel 文件加载数据并进行基本的信息打印。
    """
    try:
        df = pd.read_excel(filepath)
        print("Excel 文件加载成功！")
        print("数据维度:", df.shape)
        print("\n前5行数据预览:")
        print(df.head())
        print("\n数据信息概览:")
        df.info()
        return df
    except FileNotFoundError:
        print(f"错误：文件未找到于 '{filepath}'")
        return None
    except Exception as e:
        print(f"读取 Excel 文件时发生错误: {e}")
        return None

# --- 2. 数据预处理与特征工程 ---
def preprocess_data(df):
    """
    对数据进行清洗、编码和特征工程。
    """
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

# --- 3. 模型训练与评估 ---
def train_and_evaluate(df_processed):
    """
    划分数据集，训练LightGBM模型，并进行评估。
    """
    X = df_processed.drop('修复模式', axis=1)
    y = df_processed['修复模式']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"数据集划分完成: 训练集 {X_train.shape[0]} 条, 测试集 {X_test.shape[0]} 条。")

    lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)

    print("\n--- 开始训练LightGBM模型 ---")
    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric=['logloss', 'auc'],
        callbacks=[lgb.early_stopping(10, verbose=False)]
    )
    print("--- 模型训练完成 ---\n")

    y_pred = lgbm.predict(X_test)
    y_pred_proba = lgbm.predict_proba(X_test)[:, 1]

    print("--- 模型评估报告 ---")
    print(f"测试集准确率 (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
    print(f"测试集AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print("\n分类报告 (Classification Report):")
    print(classification_report(y_test, y_pred, target_names=['自然恢复', '工程修复']))
    
    return lgbm, X_test, y_test

# --- 4. 可视化 (已更新为保存图表) ---
def visualize_results(model, X_test, y_test):
    """
    生成所有需要的可视化图表并保存到文件。
    """
    print("\n--- 开始生成并保存可视化图表 ---")
    plt.style.use('seaborn-v0_8-whitegrid')

    # --- 1. 训练过程可视化 ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    lgb.plot_metric(model, metric='logloss', ax=ax1, title='训练过程 - LogLoss')
    lgb.plot_metric(model, metric='auc', ax=ax2, title='训练过程 - AUC')
    fig1.suptitle('模型训练过程评估指标', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot1_path = 'output_1.0_training_process.png'
    plt.savefig(plot1_path) # 保存图表
    print(f"训练过程图已保存至: {plot1_path}")
    plt.close(fig1) # 关闭图表以释放内存

    # --- 2. 特征重要性可视化 ---
    fig2, ax3 = plt.subplots(figsize=(12, 8))
    lgb.plot_importance(model, ax=ax3, max_num_features=20, height=0.8)
    ax3.set_title('特征重要性排序 (Top 20)', fontsize=16)
    plt.tight_layout()
    plot2_path = 'output_1.0_feature_importance.png'
    plt.savefig(plot2_path) # 保存图表
    print(f"特征重要性图已保存至: {plot2_path}")
    plt.close(fig2)

    # --- 3. 混淆矩阵可视化 ---
    fig3, ax4 = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=['自然恢复', '工程修复'],
        cmap='Blues', ax=ax4
    )
    ax4.set_title('混淆矩阵', fontsize=16)
    plot3_path = 'output_1.0_confusion_matrix.png'
    plt.savefig(plot3_path) # 保存图表
    print(f"混淆矩阵图已保存至: {plot3_path}")
    plt.close(fig3)
    
    print("--- 可视化图表生成完毕 ---")

# --- 主函数 ---
if __name__ == '__main__':
    
    output_filepath = 'output1.0.txt'
    # 使用 'with' 语句重定向标准输出到文件
    with open(output_filepath, 'w', encoding='utf-8') as f:
        original_stdout = sys.stdout  # 保存原始标准输出
        sys.stdout = f  # 将标准输出重定向到文件

        try:
            print("==========================================================")
            print("           矿山修复模式智能分类模型 - v1.0 运行日志         ")
            print("==========================================================\n")
            
            filepath = 'train_all_points.xlsx' 
            
            df = load_data(filepath)
            if df is not None:
                df_processed, target_encoder = preprocess_data(df)
                model, X_test, y_test = train_and_evaluate(df_processed)
                visualize_results(model, X_test, y_test)
            
            print("\n==========================================================")
            print("                         运行成功完成                      ")
            print("==========================================================")

        except Exception as e:
            # 如果发生错误，也记录到日志中
            print("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"发生错误: {e}")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        finally:
            # 确保无论如何都恢复标准输出
            sys.stdout = original_stdout
    
    # 在控制台打印最终提示信息
    print(f"脚本运行完成。所有文本输出已保存到 '{output_filepath}'。")
    print("所有图表已保存为 .png 文件。")