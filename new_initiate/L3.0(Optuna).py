# v2.0-Performance.py
# ================================================================
# 版本: v2.0-Performance
# 功能:
#  - 特征工程 (坡度分级, 对数变换, 土壤×矿种交叉等)
#  - 样本平衡 (SMOTE)
#  - 自动超参数搜索 (Optuna)
#  - LightGBM 训练 + 10 折交叉验证
#  - 可解释性: SHAP 特征重要性 & 特征相关性热力图
# ================================================================

import os
import sys
import traceback
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb

from sklearn.model_selection import learning_curve, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay

# try import optional libs
try:
    import optuna
    _HAS_OPTUNA = True
except Exception:
    _HAS_OPTUNA = False

try:
    from imblearn.over_sampling import SMOTE
    _HAS_SMOTE = True
except Exception:
    _HAS_SMOTE = False

try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False

# matplotlib chinese
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- Logger (simple) ---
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


# -------------------------
# Data load & preprocess
# -------------------------
def load_data(filepath):
    try:
        df = pd.read_excel(filepath)
        print(f"Loaded {filepath} shape={df.shape}")
        return df
    except Exception as e:
        print(f"Failed to load {filepath}: {e}")
        return None

def preprocess_data(df):
    """
    基本预处理：
    - 去列名空格
    - 目标编码
    - 坡向 sin/cos
    - 类别缺失值用众数填充并 One-Hot（土壤类型 / 矿种）
    - 数值特征中位数填充
    """
    print("\n--- preprocess_data start ---")
    df = df.copy()
    df.columns = df.columns.str.strip()

    if '修复模式' not in df.columns:
        raise ValueError("找不到目标列 '修复模式'.")

    # encode target
    target_encoder = LabelEncoder()
    df['修复模式'] = target_encoder.fit_transform(df['修复模式'])
    print("目标标签映射:", dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_))))

    # handle 坡向
    if '坡向' in df.columns:
        aspect = df['坡向'].fillna(0)
        df['坡向_cos'] = np.cos(np.deg2rad(aspect))
        df['坡向_sin'] = np.sin(np.deg2rad(aspect))
        df = df.drop(columns=['坡向'])
        print("坡向已转换为坡向_cos / 坡向_sin")

    # remove a redundant column if exists (user's earlier baseline removed '植被指数')
    if '植被指数' in df.columns:
        df = df.drop(columns=['植被指数'])
        print("移除冗余列: 植被指数")

    # categorical safe handling
    categorical_cols = [c for c in ['土壤类型', '矿种'] if c in df.columns]
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"已用众数填充 {col} -> {mode_val}")
    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)
        print("已对类别特征进行 One-Hot 编码:", categorical_cols)

    # numeric fill
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        for col in numeric_cols:
            if df[col].isnull().any():
                med = df[col].median()
                df[col].fillna(med, inplace=True)
                print(f"数值列 {col} 缺失用中位数 {med:.4f} 填充")
    else:
        print("⚠️ 未检测到数值列")

    print("--- preprocess_data done ---\n")
    return df, target_encoder


# -------------------------
# Feature engineering
# -------------------------
def feature_engineering(df):
    """
    典型增强：
    - 坡度分级（如果有 坡度 列）
    - 对数变换 (降雨量, 距居民区, 距河流)（存在时）
    - 构造土壤×矿种交叉特征（基于 One-Hot 的列名）
    """
    print("\n--- feature_engineering start ---")
    df = df.copy()

    # 坡度分级 (如果存在'坡度'列)
    if '坡度' in df.columns:
        df['坡度等级'] = pd.cut(df['坡度'], bins=[-1, 5, 15, 30, 90], labels=[0,1,2,3])
        print("添加: 坡度等级 (坡度 -> bins)")

    # 对数变换
    for col in ['降雨量', '距居民区', '距河流', '海拔', '高程']:
        if col in df.columns:
            newc = col + '_log'
            df[newc] = np.log1p(df[col].astype(float).clip(lower=0))
            print(f"添加对数特征: {newc}")

    # 交叉特征: 基于 one-hot 列名，寻找 '土壤类型_' 与 '矿种_' 前缀
    soil_cols = [c for c in df.columns if c.startswith('土壤类型_')]
    mine_cols = [c for c in df.columns if c.startswith('矿种_')]
    if soil_cols and mine_cols:
        # quick approach: for each row pick the soil and mine index names, combine
        # create two temp categorical columns by argmax
        soil_idx = np.array(df[soil_cols].values)
        mine_idx = np.array(df[mine_cols].values)
        # fallback if all zeros: choose first col
        soil_choice = [soil_cols[row.argmax()] if row.sum()>0 else soil_cols[0] for row in soil_idx]
        mine_choice = [mine_cols[row.argmax()] if row.sum()>0 else mine_cols[0] for row in mine_idx]
        cross = [s + '__' + m for s, m in zip(soil_choice, mine_choice)]
        df['土壤x矿种'] = cross
        df = pd.get_dummies(df, columns=['土壤x矿种'], prefix='交叉')
        print("添加交叉特征: 土壤x矿种 (并 One-Hot)")

    print("--- feature_engineering done ---\n")
    return df


# -------------------------
# Balance with SMOTE
# -------------------------
def balance_with_smote(X, y):
    if not _HAS_SMOTE:
        print("imblearn not installed, skip SMOTE. Install 'imblearn' to enable SMOTE.")
        return X, y
    print("Applying SMOTE to balance classes...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    print("Before:", np.bincount(y), "After:", np.bincount(y_res))
    return X_res, y_res


# -------------------------
# Optuna hyperparam tuning
# -------------------------
def optuna_tune(X, y, n_trials=30):
    if not _HAS_OPTUNA:
        print("Optuna not installed, skip tuning. Install 'optuna' to enable auto tuning.")
        return None

    def objective(trial):
        param = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 16, 64),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 5.0),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        }
        model = lgb.LGBMClassifier(**param, n_estimators=300, random_state=42)
        score = cross_val_score(model, X, y, cv=5, scoring='roc_auc', n_jobs=-1).mean()
        return score

    study = optuna.create_study(direction='maximize')
    print(f"Start Optuna tuning for {n_trials} trials ...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print("Optuna best value:", study.best_value)
    print("Optuna best params:", study.best_params)
    return study.best_params


# -------------------------
# Train & evaluate
# -------------------------
def train_and_evaluate(df_processed, params=None, use_cv=True):
    """
    params: dict 用来覆盖默认参数（例如 optuna 返回的）
    """
    print("\n--- train_and_evaluate start ---")
    X = df_processed.drop(columns=['修复模式'])
    y = df_processed['修复模式']

    # default params (good baseline)
    default_params = {
        'objective': 'binary',
        'random_state': 42,
        'n_estimators': 300,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'reg_alpha': 0.0,
        'reg_lambda': 0.0,
        'subsample': 1.0,
        'colsample_bytree': 1.0,
        'verbose': -1
    }

    if params:
        default_params.update(params)

    print("Model params:", default_params)

    # Optional: SMOTE balance
    X_train_for_balance = X.copy()
    y_train_for_balance = y.copy()
    X_res, y_res = balance_with_smote(X_train_for_balance, y_train_for_balance)

    # choose X_use and y_use
    X_use, y_use = (X_res, y_res) if (len(y_res) != len(y)) else (X, y)

    model = lgb.LGBMClassifier(**default_params)

    # cross validation metrics
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    if use_cv:
        print("Running cross validation ...")
        cv_accuracy = cross_val_score(model, X_use, y_use, cv=cv, scoring='accuracy', n_jobs=-1)
        cv_auc = cross_val_score(model, X_use, y_use, cv=cv, scoring='roc_auc', n_jobs=-1)
        print(f"CV Accuracy: {np.mean(cv_accuracy):.4f} ± {np.std(cv_accuracy):.4f}")
        print(f"CV AUC     : {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")

        # cross_val_predict for confusion matrix and ROC
        y_pred_cv = cross_val_predict(model, X_use, y_use, cv=cv, n_jobs=-1)
        try:
            y_pred_proba_cv = cross_val_predict(model, X_use, y_use, cv=cv, method='predict_proba', n_jobs=-1)[:,1]
        except Exception:
            # fallback: if predict_proba not available
            y_pred_proba_cv = np.zeros_like(y_pred_cv, dtype=float)
    else:
        cv_accuracy = cv_auc = None
        y_pred_cv = np.zeros(len(y))
        y_pred_proba_cv = np.zeros(len(y))

    # final train on whole (balanced) data
    print("Training final model on full data ...")
    model_final = lgb.LGBMClassifier(**default_params)
    model_final.fit(X_use, y_use)
    print("Final model trained.")

    # classification report on CV predictions (if available)
    if use_cv:
        print("\nClassification report (CV predictions):")
        try:
            print(classification_report(y_use, y_pred_cv, target_names=['工程修复', '自然恢复']))
        except Exception as e:
            print("Failed to print classification_report:", e)

    print("--- train_and_evaluate done ---\n")
    # return final model and relevant artifacts; note X,X_use may differ after SMOTE
    return model_final, X, y, X_use, y_use, y_pred_cv, y_pred_proba_cv, cv_accuracy, cv_auc


# -------------------------
# Visualization & Export
# -------------------------
def feature_correlation_heatmap(df, output_dir):
    print("Generating correlation heatmap ...")
    corr = df.corr()
    path = os.path.join(output_dir, 'feature_correlation_heatmap.png')
    plt.figure(figsize=(12,10))
    if _HAS_SEABORN:
        sns.heatmap(corr, cmap='coolwarm', center=0, square=True)
    else:
        plt.imshow(corr, cmap='coolwarm', interpolation='nearest')
        plt.colorbar()
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print("Saved:", path)

def visualize_results(model, X_orig, y_orig, X_train_used, y_train_used, y_pred_cv, y_pred_proba_cv, output_dir):
    font = {'family': 'SimHei', 'size': 12}
    print("Generating visualizations ...")

    # 1. learning curve (on original X_orig to keep consistent)
    try:
        train_sizes, train_scores, test_scores = learning_curve(
            estimator=model, X=X_orig, y=y_orig, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
        )
        train_mean = np.mean(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        plt.figure(figsize=(8,5))
        plt.plot(train_sizes, train_mean, 'o-', label='train')
        plt.plot(train_sizes, test_mean, 'o-', label='cv')
        plt.xlabel('训练样本数', fontdict=font)
        plt.ylabel('Accuracy', fontdict=font)
        plt.title('Learning Curve', fontdict=font)
        plt.legend()
        plt.grid(True)
        p1 = os.path.join(output_dir, 'learning_curve.png')
        plt.tight_layout(); plt.savefig(p1); plt.close()
        print("Saved:", p1)
    except Exception as e:
        print("Failed to plot learning curve:", e)

    # 2. ROC (use CV preds if exists)
    try:
        if len(y_pred_proba_cv) == len(y_orig):
            fpr, tpr, _ = roc_curve(y_orig, y_pred_proba_cv)
            auc = roc_auc_score(y_orig, y_pred_proba_cv)
            plt.figure(figsize=(6,6))
            plt.plot(fpr, tpr, lw=2, label=f'AUC={auc:.3f}')
            plt.plot([0,1],[0,1], linestyle='--')
            plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve'); plt.legend()
            p2 = os.path.join(output_dir, 'roc_curve.png')
            plt.tight_layout(); plt.savefig(p2); plt.close()
            print("Saved:", p2)
    except Exception as e:
        print("Failed to plot ROC:", e)

    # 3. feature importance
    try:
        fi = model.feature_importances_
        names = model.feature_name_
        fi_df = pd.DataFrame({'feature': names, 'importance': fi}).sort_values('importance', ascending=False)
        p3 = os.path.join(output_dir, 'feature_importance.png')
        plt.figure(figsize=(8, max(4, len(fi_df)*0.15)))
        plt.barh(fi_df['feature'].iloc[:40][::-1], fi_df['importance'].iloc[:40][::-1])
        plt.title('Feature importance (Top 40)')
        plt.tight_layout(); plt.savefig(p3); plt.close()
        print("Saved:", p3)
    except Exception as e:
        print("Failed to plot feature importance:", e)

    # 4. confusion matrix (CV)
    try:
        if len(y_pred_cv) == len(y_train_used):
            cm = confusion_matrix(y_train_used, y_pred_cv)
            disp = ConfusionMatrixDisplay(cm, display_labels=['工程修复', '自然恢复'])
            fig, ax = plt.subplots(figsize=(6,5))
            disp.plot(ax=ax, cmap='Blues')
            plt.title('Confusion Matrix (CV)')
            p4 = os.path.join(output_dir, 'confusion_matrix.png')
            plt.tight_layout(); plt.savefig(p4); plt.close()
            print("Saved:", p4)
    except Exception as e:
        print("Failed to plot confusion matrix:", e)

def shap_analysis_and_save(model, X, output_dir, max_display=30):
    if not _HAS_SHAP:
        print("SHAP not installed, skip SHAP analysis. Install 'shap' to enable it.")
        return
    try:
        print("Running SHAP analysis ...")
        # try TreeExplainer for tree models
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        # summary bar
        pbar = os.path.join(output_dir, 'shap_summary_bar.png')
        shap.summary_plot(shap_values, X, plot_type="bar", max_display=max_display, show=False)
        plt.tight_layout(); plt.savefig(pbar); plt.close()
        print("Saved:", pbar)
        # summary dot
        pdot = os.path.join(output_dir, 'shap_summary_dot.png')
        shap.summary_plot(shap_values, X, show=False)
        plt.tight_layout(); plt.savefig(pdot); plt.close()
        print("Saved:", pdot)
        # optionally save shap values (numpy) for later analysis
        try:
            np.save(os.path.join(output_dir, 'shap_values.npy'), shap_values)
            print("Saved shap_values.npy")
        except Exception:
            pass
    except Exception as e:
        print("SHAP analysis error:", e)


def save_results_to_excel(model, X, y, y_pred_cv, cv_accuracy, cv_auc, output_dir):
    try:
        excel_path = os.path.join(output_dir, 'evaluation_report.xlsx')
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # metrics
            metrics_summary = pd.DataFrame({
                'Metric': ['Accuracy', 'AUC'],
                'Mean Score': [np.mean(cv_accuracy) if cv_accuracy is not None else None,
                               np.mean(cv_auc) if cv_auc is not None else None],
                'Std': [np.std(cv_accuracy) if cv_accuracy is not None else None,
                        np.std(cv_auc) if cv_auc is not None else None]
            })
            metrics_summary.to_excel(writer, sheet_name='Metrics Summary', index=False)
            # classification report (if we have preds)
            if y_pred_cv is not None and len(y_pred_cv) == len(y):
                rep = classification_report(y, y_pred_cv, target_names=['工程修复', '自然恢复'], output_dict=True)
                pd.DataFrame(rep).transpose().to_excel(writer, sheet_name='Classification Report')
            # feature importance
            try:
                fi_df = pd.DataFrame({'Feature': model.feature_name_, 'Importance': model.feature_importances_}).sort_values('Importance', ascending=False)
                fi_df.to_excel(writer, sheet_name='Feature Importance', index=False)
            except Exception:
                pass
        print("Saved evaluation Excel:", excel_path)
    except Exception as e:
        print("Failed to save excel:", e)


# -------------------------
# Main execution
# -------------------------
def main():
    output_dir = 'output_v3.0_performance'
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, 'run_log.txt')
    logger = Logger(log_path, terminal_on=True)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        print("="*80)
        print("Running v3.0-Performance (LightGBM + Optuna + SMOTE + SHAP)")
        print("="*80)

        filepath = 'train_all_points.xlsx'
        df = load_data(filepath)
        if df is None:
            raise FileNotFoundError(f"File not found: {filepath}")

        df_proc, target_enc = preprocess_data(df)
        df_proc = feature_engineering(df_proc)

        # correlation heatmap
        try:
            feature_correlation_heatmap(df_proc.drop(columns=['修复模式']), output_dir)
        except Exception as e:
            print("Failed feature correlation heatmap:", e)

        # prepare X,y
        X_full = df_proc.drop(columns=['修复模式'])
        y_full = df_proc['修复模式']

        # Optuna tuning (if available)
        tuned_params = None
        if _HAS_OPTUNA:
            try:
                tuned_params = optuna_tune(X_full, y_full, n_trials=30)
                # Optuna returns params tuned for LGBM but includes metric etc. We keep relevant keys.
                if tuned_params is not None:
                    # convert to LGBM usable params
                    tuned_params_filtered = {k: tuned_params[k] for k in tuned_params}
                    print("Using tuned params:", tuned_params_filtered)
                else:
                    tuned_params_filtered = None
            except Exception as e:
                print("Optuna tuning failed:", e)
                tuned_params_filtered = None
        else:
            print("Optuna not available; skip tuning.")
            tuned_params_filtered = None

        # train & eval (this function internally applies SMOTE)
        model_final, X_orig, y_orig, X_used, y_used, y_pred_cv, y_pred_proba_cv, cv_acc, cv_auc = train_and_evaluate(
            df_proc, params=tuned_params_filtered if tuned_params_filtered else None, use_cv=True
        )

        # visualizations
        visualize_results(model_final, X_orig, y_orig, X_used, y_used, y_pred_cv, y_pred_proba_cv, output_dir)

        # SHAP explainability
        shap_analysis_and_save(model_final, X_used, output_dir)

        # save excel summary
        save_results_to_excel(model_final, X_orig, y_orig if y_orig is not None else y_used, y_pred_cv, cv_acc, cv_auc, output_dir)

        print("\nAll done. Outputs saved to:", output_dir)

    except Exception as e:
        sys.stdout = original_stdout
        print("Fatal error:", e)
        traceback.print_exc()
    finally:
        sys.stdout = original_stdout
        logger.close()


if __name__ == '__main__':
    main()
