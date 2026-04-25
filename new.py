import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
import statsmodels.api as sm
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
import shap
import scipy.stats as st
import os
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 建立输出目录
# ---------------------------------------------------------
image_dirs = ['images/eda', 'images/model', 'images/shap', 'images/tables']
for d in image_dirs:
    os.makedirs(d, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ---------------------------------------------------------
# 1. 数据加载与预处理 (回应 Reviewer 3: 处理不平衡 & 插补)
# ---------------------------------------------------------
print("=== 1. Data Loading & Preprocessing ===")
df = pd.read_csv('data/cancer-risk-factors.csv')
breast_cancer_df = df[df['Cancer_Type'].str.lower() == 'breast'].copy()

features = ['Age', 'Gender', 'Smoking', 'Alcohol_Use', 'Obesity',
            'Family_History', 'Diet_Red_Meat', 'Diet_Salted_Processed',
            'Fruit_Veg_Intake', 'Physical_Activity', 'Air_Pollution',
            'Occupational_Hazards', 'BRCA_Mutation', 'H_Pylori_Infection',
            'Calcium_Intake', 'BMI', 'Physical_Activity_Level']
target = 'Risk_Level'

X = breast_cancer_df[features]
y_raw = breast_cancer_df[target]

# 降维：将目标变量转换为二分类 ('High' vs 'Low/Medium')
print("Merging Risk Levels to binary (High vs Low/Medium) to address imbalance...")
y_binary = np.where(y_raw.str.lower() == 'high', 1, 0)

# 缺失值中位数插补
print("Applying Median Imputation for missing values...")
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=features)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

# ---------------------------------------------------------
# 2. 多因素回归分析 (回应 Reviewer 3: 控制混杂变量)
# ---------------------------------------------------------
print("\n=== 2. Multivariable Logistic Regression ===")
X_sm = sm.add_constant(X_scaled_df)
logit_model = sm.Logit(y_binary, X_sm)
result = logit_model.fit(disp=0)

# 保存 OR 和 95% CI
params = result.params
conf = result.conf_int()
conf['Odds Ratio'] = np.exp(params)
conf.columns = ['2.5%', '97.5%', 'Odds Ratio']
conf['p-value'] = result.pvalues
conf.to_csv('images/tables/multivariable_analysis.csv')
print("Multivariable stats saved to 'multivariable_analysis.csv'")

# ---------------------------------------------------------
# 3. 多模型基准对比 & 交叉验证 (回应 Reviewer 1 & 3)
# ---------------------------------------------------------
print("\n=== 3. Model Training & 5-Fold Cross Validation ===")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
    'MLP (Neural Network)': MLPClassifier(hidden_layer_sizes=(64, 32), random_state=42, max_iter=500)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {m: {'acc': [], 'auc': [], 'y_true': [], 'y_prob': []} for m in models}

for fold, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y_binary)):
    X_train, y_train = X_scaled[train_idx], y_binary[train_idx]
    X_test, y_test = X_scaled[test_idx], y_binary[test_idx]

    # 训练集进行 SMOTE 处理
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results[name]['acc'].append(accuracy_score(y_test, y_pred))
        results[name]['auc'].append(roc_auc_score(y_test, y_prob))
        results[name]['y_true'].extend(y_test)
        results[name]['y_prob'].extend(y_prob)


# 计算 95% 置信区间
def mean_ci(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), st.sem(a)
    h = se * st.t.ppf((1 + confidence) / 2., n - 1)
    return f"{m:.3f} ({m - h:.3f}-{m + h:.3f})"


print("\nModel Performance (5-Fold CV with 95% CI):")
for name in models:
    print(f"{name}:")
    print(f"  Accuracy: {mean_ci(results[name]['acc'])}")
    print(f"  AUC:      {mean_ci(results[name]['auc'])}")

# ---------------------------------------------------------
# 4. 绘制 ROC 曲线与 校准度曲线 (Calibration Curve)
# ---------------------------------------------------------
print("\n=== 4. Plotting Curves ===")

# ROC 曲线
plt.figure(figsize=(8, 6))
for name in models:
    fpr, tpr, _ = roc_curve(results[name]['y_true'], results[name]['y_prob'])
    auc_val = np.mean(results[name]['auc'])
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves (5-Fold Cross Validation)')
plt.legend(loc='lower right')
plt.savefig('images/model/roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

# 校准度曲线 (Calibration Curve)
plt.figure(figsize=(8, 6))
ax1 = plt.subplot2grid((1, 1), (0, 0))
ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
for name in models:
    prob_true, prob_pred = calibration_curve(results[name]['y_true'], results[name]['y_prob'], n_bins=10)
    brier = brier_score_loss(results[name]['y_true'], results[name]['y_prob'])
    ax1.plot(prob_pred, prob_true, "s-", label=f"{name} (Brier={brier:.3f})")

ax1.set_ylabel("Fraction of positives")
ax1.set_xlabel("Mean predicted value")
ax1.set_title('Calibration Plots (Reliability Curve)')
ax1.legend(loc="lower right")
plt.savefig('images/model/calibration_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nAnalysis completed. Updated charts and tables are saved in the 'images' folder.")