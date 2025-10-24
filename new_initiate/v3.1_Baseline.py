# ================================================================
# 版本: v3.1-Baseline
# 功能:
#  - 纯 LightGBM 分类框架（不含村子距离）
#  - 包含: 特征工程、SMOTE（可选）、Optuna（可选）、SHAP（可选）
#  - 输出完整日志、可视化与Excel报告
# ================================================================

import os, sys, traceback, warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay

# optional dependencies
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

# Matplotlib Chinese font
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ================================================================
# Logger
# ================================================================
class Logger:
    def __init__(self, path, term_on=True):
        self.term = sys.stdout
        self.f = open(path, 'w', encoding='utf-8')
        self.term_on = term_on
    def write(self, s):
        if self.term_on: self.term.write(s)
        self.f.write(s)
    def flush(self):
        self.f.flush()
    def close(self):
        self.f.close()


# ================================================================
# 数据加载与预处理
# ================================================================
def load_data(path):
    try:
        df = pd.read_excel(path)
        print(f"✅ 成功加载文件 {path}, 形状={df.shape}")
        return df
    except Exception as e:
        print("❌ 加载失败:", e)
        return None


def preprocess_data(df):
    print("\n--- 数据预处理 ---")
    df = df.copy()
    df.columns = df.columns.str.strip()

    if '修复模式' not in df.columns:
        raise ValueError("未找到列 '修复模式'")

    le = LabelEncoder()
    df['修复模式'] = le.fit_transform(df['修复模式'])
    print("目标编码映射:", dict(zip(le.classes_, le.transform(le.classes_))))

    if '坡向' in df.columns:
        df['坡向_cos'] = np.cos(np.deg2rad(df['坡向']))
        df['坡向_sin'] = np.sin(np.deg2rad(df['坡向']))
        df.drop(columns=['坡向'], inplace=True)
        print("已转换 '坡向' -> sin/cos 特征")

    categorical_cols = [c for c in ['土壤类型', '矿种'] if c in df.columns]
    for c in categorical_cols:
        if df[c].isnull().any():
            val = df[c].mode().iloc[0]
            df[c].fillna(val, inplace=True)
    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)
        print("已One-Hot编码:", categorical_cols)

    for c in df.select_dtypes(include=[np.number]).columns:
        if df[c].isnull().any():
            df[c].fillna(df[c].median(), inplace=True)
    print("✅ 数据预处理完成\n")
    return df, le


# ================================================================
# 特征工程
# ================================================================
def feature_engineering(df):
    print("\n--- 特征工程 ---")
    df = df.copy()

    # 坡度等级
    if '坡度' in df.columns:
        df['坡度等级'] = pd.cut(df['坡度'], bins=[-1,5,15,30,90], labels=[0,1,2,3])
        print("添加特征: 坡度等级")

    # 对数变换
    for c in ['降雨量', '距居民区', '距河流', '海拔', '高程']:
        if c in df.columns:
            df[c+'_log'] = np.log1p(df[c].clip(lower=0))
            print("添加特征:", c+'_log')

    # 土壤x矿种交叉项
    soil_cols = [c for c in df.columns if c.startswith('土壤类型_')]
    mine_cols = [c for c in df.columns if c.startswith('矿种_')]
    if soil_cols and mine_cols:
        cross = []
        for i in range(len(df)):
            sidx = np.argmax(df[soil_cols].iloc[i].values)
            midx = np.argmax(df[mine_cols].iloc[i].values)
            cross.append(soil_cols[sidx] + "__" + mine_cols[midx])
        df['土壤x矿种'] = cross
        df = pd.get_dummies(df, columns=['土壤x矿种'], prefix='交叉')
        print("添加交叉特征: 土壤x矿种")

    print("✅ 特征工程完成\n")
    return df


# ================================================================
# SMOTE 采样
# ================================================================
def apply_smote(X, y):
    if not _HAS_SMOTE:
        print("⚠️ 未安装 imblearn，跳过SMOTE。")
        return X, y
    try:
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        print("✅ SMOTE完成，样本数变化:", np.bincount(y), "→", np.bincount(y_res))
        return X_res, y_res
    except Exception as e:
        print("SMOTE失败:", e)
        return X, y


# ================================================================
# Optuna 调参
# ================================================================
def optuna_tuning(X, y, n_trials=25):
    if not _HAS_OPTUNA:
        print("⚠️ 未安装Optuna，跳过调参。")
        return None

    def objective(trial):
        param = {
            'objective': 'binary', 'metric': 'auc', 'verbosity': -1,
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
        return cross_val_score(model, X, y, cv=5, scoring='roc_auc', n_jobs=-1).mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print("✅ Optuna最佳参数:", study.best_params)
    return study.best_params


# ================================================================
# 模型训练与评估
# ================================================================
def train_and_evaluate(df, params_override=None):
    print("\n--- 模型训练与评估 ---")
    X = df.drop(columns=['修复模式'])
    y = df['修复模式']

    params = {
        'objective': 'binary', 'random_state': 42, 'n_estimators': 300,
        'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': -1,
        'reg_alpha': 0.0, 'reg_lambda': 0.0,
        'subsample': 1.0, 'colsample_bytree': 1.0, 'verbose': -1
    }
    if params_override: params.update(params_override)

    X_used, y_used = apply_smote(X, y)

    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(10, shuffle=True, random_state=42)

    cv_acc = cross_val_score(model, X_used, y_used, cv=cv, scoring='accuracy', n_jobs=-1)
    cv_auc = cross_val_score(model, X_used, y_used, cv=cv, scoring='roc_auc', n_jobs=-1)
    print(f"CV Accuracy: {cv_acc.mean():.4f}, AUC: {cv_auc.mean():.4f}")

    y_pred_cv = cross_val_predict(model, X_used, y_used, cv=cv, n_jobs=-1)
    y_pred_proba = cross_val_predict(model, X_used, y_used, cv=cv, method='predict_proba', n_jobs=-1)[:,1]

    print("\n分类报告:")
    print(classification_report(y_used, y_pred_cv, target_names=['工程修复', '自然恢复']))

    model.fit(X_used, y_used)
    return model, X, y, X_used, y_used, y_pred_cv, y_pred_proba, cv_acc, cv_auc


# ================================================================
# 可视化与解释
# ================================================================
def visualize_all(model, X, y, y_pred_cv, y_pred_proba, outdir):
    os.makedirs(outdir, exist_ok=True)

    # ROC 曲线
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    auc = roc_auc_score(y, y_pred_proba)
    plt.figure(); plt.plot(fpr, tpr, label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],'--')
    plt.legend(); plt.title("ROC 曲线"); plt.tight_layout()
    plt.savefig(os.path.join(outdir,'roc_curve.png')); plt.close()

    # 特征重要性
    fi_df = pd.DataFrame({'Feature': model.feature_name_, 'Importance': model.feature_importances_}).sort_values('Importance', ascending=False)
    plt.figure(figsize=(10, max(5, len(fi_df)*0.2)))
    plt.barh(fi_df['Feature'].iloc[:30][::-1], fi_df['Importance'].iloc[:30][::-1])
    plt.title("Top 30 特征重要性"); plt.tight_layout()
    plt.savefig(os.path.join(outdir,'feature_importance.png')); plt.close()

    # 混淆矩阵
    cm = confusion_matrix(y, y_pred_cv)
    disp = ConfusionMatrixDisplay(cm, display_labels=['工程修复', '自然恢复'])
    disp.plot(cmap='Blues')
    plt.title("混淆矩阵"); plt.tight_layout()
    plt.savefig(os.path.join(outdir,'confusion_matrix.png')); plt.close()

    print("✅ 可视化输出完成")


def shap_explain(model, X, outdir):
    if not _HAS_SHAP:
        print("⚠️ 未安装SHAP，跳过解释。")
        return
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        shap.summary_plot(shap_values, X, show=False)
        plt.tight_layout(); plt.savefig(os.path.join(outdir,'shap_summary_dot.png')); plt.close()
        shap.summary_plot(shap_values, X, plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(outdir,'shap_summary_bar.png')); plt.close()
        print("✅ SHAP解释图已保存")
    except Exception as e:
        print("SHAP失败:", e)


# ================================================================
# 主函数
# ================================================================
def main():
    outdir = 'output_v3.1_baseline'
    os.makedirs(outdir, exist_ok=True)
    sys.stdout = Logger(os.path.join(outdir,'log.txt'))

    try:
        df = load_data('train_all_points.xlsx')
        df_proc, le = preprocess_data(df)
        df_fe = feature_engineering(df_proc)

        tuned = None
        if _HAS_OPTUNA:
            tuned = optuna_tuning(df_fe.drop(columns=['修复模式']), df_fe['修复模式'], n_trials=25)

        model, X, y, X_used, y_used, y_pred_cv, y_pred_proba, cv_acc, cv_auc = train_and_evaluate(df_fe, params_override=tuned)

        visualize_all(model, X_used, y_used, y_pred_cv, y_pred_proba, outdir)
        shap_explain(model, X_used, outdir)

        print("\n✅ 全流程完成，结果保存在:", outdir)
    except Exception as e:
        print("❌ 运行错误:", e)
        traceback.print_exc()


if __name__ == '__main__':
    main()
