# =================================================================================
#  版本更新说明 (Version 2.0)
# =================================================================================
#  1. 解决多重共线性问题 (核心改进):
#     - 基于 V1.9.2 的相关性分析结果，显式移除了与“植被覆盖度”高度相关的
#       冗余特征“植被指数”，以提升模型的稳定性和可解释性。
#
#  2. 寻找正则化平衡点 (核心改进):
#     - 将 V1.9.2 中过于强力的正则化参数回调到一个更温和的水平，
#       旨在缓解欠拟合问题，在抑制过拟合的同时恢复模型的性能。
#     - 'num_leaves': 15 -> 20
#     - 'reg_alpha' (L1): 5.0 -> 2.0
#     - 'reg_lambda' (L2): 10.0 -> 5.0
#
#  3. 更新输出文件夹:
#     - 所有输出将保存到新的 "output_v2.0" 文件夹中。
# =================================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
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


# --- 日志类 ---
class Logger:
    def __init__(self, filepath, terminal_on=True):
        self.terminal = sys.stdout
        self.log_file = open(filepath, 'w', encoding='utf-8')
        self.terminal_on = terminal_on
    def write(self, message):
        if self.terminal_on:
            self.terminal.write(message)
        self.log_file.write(message)
    def flush(self):
        if self.terminal_on:
            self.terminal.flush()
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

    # 核心修改: 移除与“植被覆盖度”高度相关的冗余特征“植被指数”
    if '植被指数' in df_processed.columns:
        df_processed = df_processed.drop('植被指数', axis=1)
        print("已移除冗余特征: '植被指数'")

    # 目标变量编码
    target_encoder = LabelEncoder()
    df_processed['修复模式'] = target_encoder.fit_transform(df_processed['修复模式'])
    print(f"目标变量 '修复模式' 编码映射: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

    # 坡向 sin/cos 转换
    aspect_deg = df_processed['坡向']
    df_processed['坡向_cos'] = np.cos(np.deg2rad(aspect_deg))
    df_processed['坡向_sin'] = np.sin(np.deg2rad(aspect_deg))
    df_processed = df_processed.drop('坡向', axis=1)
    print("已对 '坡向' 进行周期性特征工程 (sin/cos变换)。")

    # 类别特征处理
    categorical_cols = ['土壤类型', '矿种']
    for col in categorical_cols:
        if col in df_processed.columns and df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)
            print(f"已使用众数 '{mode_val}' 填充 '{col}' 列的缺失值。")

    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, prefix=categorical_cols)
    print("已对 '土壤类型' 和 '矿种' 进行One-Hot编码。")

    # 数值特征缺失值填充
    numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_features:
        print("⚠️ 未检测到数值型特征，跳过中位数填充。")
    else:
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
    corr = df_processed.corr()

    corr_path = os.path.join(output_dir, 'feature_correlation_heatmap_2.0.png')
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap='coolwarm', center=0, square=True, cbar=True)
    plt.title("特征相关性热力图 (V2.0)", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(corr_path)
    plt.close()
    print(f"✅ 特征相关性热力图已保存至: {corr_path}")
    
    # 检测高相关特征
    # 使用上三角矩阵避免重复报告
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr_pairs = [(column, index, upper.loc[index, column]) for column in upper.columns for index in upper.index if abs(upper.loc[index, column]) > 0.9]

    if high_corr_pairs:
        print("\n⚠️ 检测到可能冗余的高相关特征 (|r|>0.9)：")
        for i, j, v in high_corr_pairs:
            print(f"   {i} ↔ {j} 相关系数={v:.3f}")
    else:
        print("✅ 未发现明显的高相关特征。")
    print("--- 特征相关性分析完成 ---\n")


# --- 交叉验证与模型训练 ---
def perform_cv_and_train(df_processed):
    X = df_processed.drop('修复模式', axis=1)
    y = df_processed['修复模式']

    # 核心修改: 回调正则化参数至一个更温和的水平
    params = {
        'objective': 'binary',
        'random_state': 42,
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': 20,       # 从 15 回调至 20
        'verbose': -1,
        'reg_alpha': 2.0,       # 从 5.0 回调至 2.0
        'reg_lambda': 5.0       # 从 10.0 回调至 5.0
    }

    print("\n--- 模型参数 (V2.0) ---")
    print(params)
    print("-" * 20)

    model = lgb.LGBMClassifier(**params, class_weight='balanced')

    print("\n--- 开始执行10折交叉验证 ---")
    cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    cv_accuracy = cross_val_score(model, X, y, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
    cv_auc = cross_val_score(model, X, y, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)

    print("--- 交叉验证评估报告 ---")
    print(f"交叉验证准确率 (Accuracy): {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
    print(f"交叉验证 AUC: {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")

    print("\n正在生成交叉验证的预测结果...")
    y_pred_cv = cross_val_predict(model, X, y, cv=cv_strategy, n_jobs=-1)
    y_pred_proba_cv = cross_val_predict(model, X, y, cv=cv_strategy, method='predict_proba', n_jobs=-1)[:, 1]

    print("\n分类报告 (基于10折交叉验证预测):")
    print(classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复']))

    print("\n--- 在所有数据上训练最终模型 ---")
    final_model = lgb.LGBMClassifier(**params, class_weight='balanced')
    final_model.fit(X, y)
    print("--- 最终模型训练完成 ---\n")

    return final_model, X, y, y_pred_cv, y_pred_proba_cv, cv_accuracy, cv_auc


# --- 可视化 ---
def visualize_results(final_model, X, y, y_true_cv, y_pred_cv, y_pred_proba_cv, output_dir):
    print("\n--- 开始生成并保存可视化图表 ---")
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 12}

    # 更新文件名
    plot1_path = os.path.join(output_dir, 'output_2.0_learning_curve.png')
    plot2_path = os.path.join(output_dir, 'output_2.0_roc_curve.png')
    plot3_path = os.path.join(output_dir, 'output_2.0_feature_importance.png')
    plot4_path = os.path.join(output_dir, 'output_2.0_confusion_matrix.png')

    # ... (省略与之前版本相同的绘图代码)
    # 学习曲线
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=final_model, X=X, y=y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
    )
    train_mean = np.mean(train_scores, axis=1); test_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(10, 6)); plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分'); plt.plot(train_sizes, test_mean, 'o-', color='red', label='交叉验证得分'); plt.title('学习曲线 (Learning Curve)', fontproperties=font, fontsize=16); plt.xlabel('训练样本数量', fontproperties=font); plt.ylabel('准确率 (Accuracy)', fontproperties=font); plt.legend(loc='best', prop=font); plt.grid(True)
    plt.savefig(plot1_path); plt.close()

    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true_cv, y_pred_proba_cv); auc = roc_auc_score(y_true_cv, y_pred_proba_cv)
    plt.figure(figsize=(8, 7)); plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {auc:.2f})'); plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--'); plt.xlabel('假正例率 (FPR)', fontproperties=font); plt.ylabel('真正例率 (TPR)', fontproperties=font); plt.title('ROC 曲线 (基于10折交叉验证)', fontproperties=font, fontsize=16); plt.legend(loc="lower right", prop=font); plt.grid(True)
    plt.savefig(plot2_path); plt.close()

    # 特征重要性
    fig, ax = plt.subplots(figsize=(12, 10)); lgb.plot_importance(final_model, ax=ax, max_num_features=30, height=0.8); ax.set_title('特征重要性排序 (Top 30)', fontproperties=font, fontsize=16); plt.tight_layout()
    plt.savefig(plot3_path); plt.close()

    # 混淆矩阵
    fig, ax = plt.subplots(figsize=(8, 7)); disp = ConfusionMatrixDisplay(confusion_matrix(y_true_cv, y_pred_cv), display_labels=['工程修复', '自然恢复']); disp.plot(ax=ax, cmap='Blues'); plt.title('混淆矩阵 (基于10折交叉验证)', fontproperties=font, fontsize=16)
    plt.savefig(plot4_path); plt.close()

    print("--- 可视化图表生成完毕 ---")


# --- Excel结果输出 ---
def save_results_to_excel(final_model, y_true_cv, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    print("\n--- 开始将结果保存到Excel文件 ---")
    excel_path = os.path.join(output_dir, 'output_2.0_evaluation_report.xlsx')
    # ... (省略与之前版本相同的保存代码)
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
    output_dir = 'output_v2.0'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_filepath = os.path.join(output_dir, 'output_2.0_log.txt')
    logger = Logger(log_filepath, terminal_on=False)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("=" * 60)
        print("        矿山修复模式智能分类模型 - v2.0 运行日志       ")
        print("=" * 60 + "\n")

        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is not None:
            df_processed, target_encoder = preprocess_data(df)
            feature_correlation_analysis(df_processed, output_dir)
            logger.terminal_on = True
            final_model, X, y, y_pred_cv, y_pred_proba_cv, cv_acc, cv_auc = perform_cv_and_train(df_processed)
            logger.terminal_on = False
            visualize_results(final_model, X, y, y, y_pred_cv, y_pred_proba_cv, output_dir)
            save_results_to_excel(final_model, y, y_pred_cv, cv_acc, cv_auc, output_dir)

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
        logger.close()

    print(f"\n脚本运行完成。所有输出已保存至文件夹: '{output_dir}'")