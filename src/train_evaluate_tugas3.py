import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, auc, f1_score,
    precision_score, recall_score, accuracy_score, balanced_accuracy_score, confusion_matrix
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.joblevel_medians_ = {}
        self.global_median_ = 0.0

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()
        inc = pd.to_numeric(X_df['MonthlyIncome'], errors='coerce')
        self.global_median_ = float(inc.median())
        X_df['_inc_num'] = inc
        self.joblevel_medians_ = X_df.groupby('JobLevel')['_inc_num'].median().to_dict()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        inc = pd.to_numeric(X_df['MonthlyIncome'], errors='coerce')
        meds = X_df['JobLevel'].map(self.joblevel_medians_).fillna(self.global_median_)

        if 'OverTime_Flag' in X_df.columns:
            ot_flag = pd.to_numeric(X_df['OverTime_Flag'], errors='coerce').fillna(0)
        else:
            ot_flag = (X_df['OverTime'].astype(str).str.strip().str.lower() == 'yes').astype(int)

        wlb_map = {'Bad': 1, 'Good': 2, 'Better': 3, 'Best': 4}
        wlb_num = pd.to_numeric(X_df['WorkLifeBalance'], errors='coerce')
        if wlb_num.isna().any():
            extracted = X_df['WorkLifeBalance'].astype(str).str.extract(r'^(\d+)')[0]
            wlb_num = wlb_num.fillna(pd.to_numeric(extracted, errors='coerce'))
            wlb_num = wlb_num.fillna(X_df['WorkLifeBalance'].astype(str).str.strip().map(wlb_map)).fillna(3)

        years_comp = pd.to_numeric(X_df['YearsAtCompany'], errors='coerce').fillna(0)
        total_work = pd.to_numeric(X_df['TotalWorkingYears'], errors='coerce').fillna(0)

        X_df['Income_to_Level_Ratio'] = inc / meds
        X_df['Workload_Stress_Index'] = ot_flag * (5 - wlb_num)
        X_df['Company_Tenure_Ratio'] = years_comp / (total_work + 1)
        return X_df


def pr_auc_scorer(estimator, X, y):
    probs = estimator.predict_proba(X)[:, 1]
    p, r, _ = precision_recall_curve(y, probs)
    return auc(r, p)


def run_pipeline():
    for folder in ['tables', 'figures', 'docs/milestones/tugas-3']:
        os.makedirs(folder, exist_ok=True)

    df = pd.read_csv('data/processed/hr_attrition_cleaned.csv')
    if 'Attrition_Flag' in df.columns:
        df['Attrition_Flag'] = pd.to_numeric(df['Attrition_Flag'], errors='coerce').fillna(0).astype(int)
    else:
        df['Attrition_Flag'] = (df['Attrition'].astype(str).str.strip().str.lower() == 'yes').astype(int)

    exclude_cols = ['EmployeeNumber', 'Attrition', 'WorkLifeBalance_Label', 'Attrition_Flag']
    X = df[[c for c in df.columns if c not in exclude_cols]].copy()
    y = df['Attrition_Flag'].copy()

    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.17647, stratify=y_tv, random_state=42)

    fe = DomainFeatureEngineer()
    X_train_fe, X_val_fe, X_test_fe = fe.fit_transform(X_train), fe.transform(X_val), fe.transform(X_test)

    num_cols = X_train_fe.select_dtypes(include=['number']).columns.tolist()
    cat_cols = X_train_fe.select_dtypes(exclude=['number']).columns.tolist()
    prep = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

    models = {
        'Logistic Regression': LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, max_features='sqrt', class_weight='balanced', random_state=42),
        'XGBoost': XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=5.20, eval_metric='logloss', random_state=42) if HAS_XGB else GradientBoostingClassifier(n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42)
    }

    metric_rows, cv_rows, fitted_pipes, best_thresholds, test_probs_dict = [], [], {}, {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipe = Pipeline([('prep', prep), ('clf', clf)])
        pipe.fit(X_train_fe, y_train)
        fitted_pipes[name] = pipe

        val_probs = pipe.predict_proba(X_val_fe)[:, 1]
        p_val, r_val, threshs = precision_recall_curve(y_val, val_probs)
        f1_val = 2 * (p_val * r_val) / (p_val + r_val + 1e-10)
        best_idx = int(np.argmax(f1_val))
        best_t = float(threshs[best_idx]) if best_idx < len(threshs) else 0.5
        best_thresholds[name] = best_t

        for split_name, Xs, ys in [('Validation', X_val_fe, y_val), ('Testing', X_test_fe, y_test)]:
            probs = pipe.predict_proba(Xs)[:, 1]
            if split_name == 'Testing':
                test_probs_dict[name] = probs
            preds = (probs >= best_t).astype(int)
            p, r, _ = precision_recall_curve(ys, probs)
            metric_rows.append({
                'Model': name, 'Split': split_name, 'Threshold': round(best_t, 4),
                'Accuracy': round(accuracy_score(ys, preds), 4),
                'Balanced_Acc': round(balanced_accuracy_score(ys, preds), 4),
                'Precision': round(precision_score(ys, preds, zero_division=0), 4),
                'Recall': round(recall_score(ys, preds, zero_division=0), 4),
                'F1_Score': round(f1_score(ys, preds, zero_division=0), 4),
                'ROC_AUC': round(roc_auc_score(ys, probs), 4),
                'PR_AUC': round(auc(r, p), 4)
            })

        cv_res = cross_validate(
            Pipeline([('prep', prep), ('clf', clf)]), X_train_fe, y_train, cv=cv,
            scoring={'roc_auc': 'roc_auc', 'pr_auc': pr_auc_scorer, 'f1': 'f1', 'recall': 'recall'}
        )
        cv_rows.append({
            'Model': name,
            'ROC_AUC': f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
            'PR_AUC': f"{cv_res['test_pr_auc'].mean():.4f} ± {cv_res['test_pr_auc'].std():.4f}",
            'F1_Score': f"{cv_res['test_f1'].mean():.4f} ± {cv_res['test_f1'].std():.4f}",
            'Recall': f"{cv_res['test_recall'].mean():.4f} ± {cv_res['test_recall'].std():.4f}"
        })

    metrics_df, cv_df = pd.DataFrame(metric_rows), pd.DataFrame(cv_rows)
    metrics_df.to_csv('tables/model_metrics.csv', index=False)
    cv_df.to_csv('tables/cv_stability_summary.csv', index=False)

    best_model_name = metrics_df[metrics_df['Split'] == 'Validation'].sort_values('PR_AUC', ascending=False).iloc[0]['Model']
    best_t, best_probs = best_thresholds[best_model_name], test_probs_dict[best_model_name]
    best_preds = (best_probs >= best_t).astype(int)

    test_meta = df.loc[X_test.index].copy()
    test_meta['Income_to_Level_Ratio'] = X_test_fe['Income_to_Level_Ratio'].round(4)
    test_meta['Workload_Stress_Index'] = X_test_fe['Workload_Stress_Index']
    test_meta['Company_Tenure_Ratio'] = X_test_fe['Company_Tenure_Ratio'].round(4)
    test_meta['Selected_Model'], test_meta['Predicted_Prob'], test_meta['Predicted_Flag'] = best_model_name, np.round(best_probs, 4), best_preds
    test_meta['Error_Type'] = np.where(
        (test_meta['Attrition_Flag'] == 1) & (best_preds == 0), 'False Negative (FN)',
        np.where((test_meta['Attrition_Flag'] == 0) & (best_preds == 1), 'False Positive (FP)', 'Correct')
    )
    test_meta.to_csv('tables/test_predictions.csv', index=False)

    err_cols = [c for c in ['EmployeeNumber', 'Department', 'JobRole', 'OverTime', 'WorkLifeBalance', 'DistanceFromHome', 'MonthlyIncome', 'Income_to_Level_Ratio', 'Attrition_Flag', 'Predicted_Prob', 'Predicted_Flag', 'Error_Type'] if c in test_meta.columns]
    test_meta[test_meta['Error_Type'] != 'Correct'][err_cols].to_csv('tables/error_analysis_cases.csv', index=False)

    seg_rows = []
    for col in [c for c in ['OverTime', 'WorkLifeBalance', 'DistanceCategory', 'Department'] if c in test_meta.columns]:
        for val, grp in test_meta.groupby(col):
            yt, yp = grp['Attrition_Flag'], grp['Predicted_Flag']
            seg_rows.append({
                'Segment': f"{col}={val}", 'N': len(grp), 'Actual_Yes': int(yt.sum()), 'Pred_Yes': int(yp.sum()),
                'Precision': round(precision_score(yt, yp, zero_division=0), 4),
                'Recall': round(recall_score(yt, yp, zero_division=0), 4),
                'F1_Score': round(f1_score(yt, yp, zero_division=0), 4)
            })
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv('tables/segment_evaluation.csv', index=False)

    fair_rows = []
    for col in [c for c in ['Gender', 'Department'] if c in test_meta.columns]:
        for val, grp in test_meta.groupby(col):
            tn, fp, fn, tp = confusion_matrix(grp['Attrition_Flag'], grp['Predicted_Flag'], labels=[0, 1]).ravel()
            fair_rows.append({
                'Attribute': col, 'Subgroup': str(val), 'N': len(grp), 'Selection_Rate': round(grp['Predicted_Flag'].mean(), 4),
                'TPR': round(tp / (tp + fn) if (tp + fn) > 0 else 0.0, 4), 'FPR': round(fp / (fp + tn) if (fp + tn) > 0 else 0.0, 4)
            })
    pd.DataFrame(fair_rows).to_csv('tables/fairness_audit.csv', index=False)

    # Visualisasi 1: ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probs in test_probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        p, r, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        axes[1].plot(r, p, label=f"{name} (AUC={auc(r, p):.3f})")
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].set_title('ROC Curve (Test)')
    axes[0].legend()
    axes[1].set_title('Precision-Recall Curve (Test)')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig('figures/roc_pr_curves.png', dpi=200)
    plt.close()

    # Visualisasi 2: Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, probs) in zip(axes, test_probs_dict.items()):
        cm = confusion_matrix(y_test, (probs >= best_thresholds[name]).astype(int))
        ax.imshow(cm, cmap='Blues')
        ax.set_title(f"{name}\n(t={best_thresholds[name]:.2f})")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['No', 'Yes'])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['No', 'Yes'])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12)
    plt.tight_layout()
    plt.savefig('figures/confusion_matrices.png', dpi=200)
    plt.close()

    # Visualisasi 3: Feature Importance
    rf_pipe = fitted_pipes['Random Forest']
    feat_names = [f.replace('num__', '').replace('cat__', '') for f in rf_pipe.named_steps['prep'].get_feature_names_out()]
    imps = rf_pipe.named_steps['clf'].feature_importances_
    top_idx = np.argsort(imps)[-15:]
    plt.figure(figsize=(9, 6))
    plt.barh([feat_names[i] for i in top_idx], imps[top_idx], color='#2b5c8f')
    plt.title('Top 15 Feature Importance (Random Forest)')
    plt.tight_layout()
    plt.savefig('figures/feature_importance_comparison.png', dpi=200)
    plt.close()

    # Visualisasi 4: Segment Error Analysis
    plt.figure(figsize=(10, 5))
    x_pos = np.arange(len(seg_df))
    plt.bar(x_pos - 0.18, seg_df['Precision'], width=0.35, label='Precision', color='#4a7c59')
    plt.bar(x_pos + 0.18, seg_df['Recall'], width=0.35, label='Recall', color='#d95f02')
    plt.xticks(x_pos, seg_df['Segment'], rotation=35, ha='right')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.title(f'Evaluasi Segmen ({best_model_name} - Test)')
    plt.tight_layout()
    plt.savefig('figures/segment_error_analysis.png', dpi=200)
    plt.close()

    with open('docs/milestones/tugas-3/experiment_metadata.json', 'w', encoding='utf-8') as f:
        json.dump({
            'dataset': 'data/processed/hr_attrition_cleaned.csv', 'rows': len(df), 'seed': 42, 'cv_folds': 5,
            'best_model': best_model_name, 'thresholds': {k: round(v, 4) for k, v in best_thresholds.items()}
        }, f, indent=2)
    with open('docs/milestones/tugas-3/experiment_log.md', 'w', encoding='utf-8') as f:
        f.write(f"# Log Eksperimen Tugas 3\n\nModel terbaik (PR-AUC Validation): **{best_model_name}** (threshold={best_t:.4f})\n\n## Metrik Evaluasi\n\n{metrics_df.to_markdown(index=False)}\n")

    print("\n=== SELESAI! TABEL 3.1: MODEL METRICS ===")
    print(metrics_df.to_string(index=False))
    print("\n=== TABEL 3.2A: 5-FOLD CV STABILITY ===")
    print(cv_df.to_string(index=False))
    print("\n=== TABEL 3.2B: SEGMENT EVALUATION ===")
    print(seg_df.to_string(index=False))


if __name__ == '__main__':
    run_pipeline()