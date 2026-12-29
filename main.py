
import os
import pandas as pd
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sklearn.utils import resample


# ============================================================
# 1. LOAD AND PREPARE DATASET
# ============================================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

file_path = "default of credit card clients.xls"

df = pd.read_excel(file_path, engine="calamine")

# Fix column names using the first row
df.columns = df.iloc[0].astype(str).str.strip()
df = df.iloc[1:].reset_index(drop=True)

# Convert columns to numeric values
df = df.apply(pd.to_numeric, errors="coerce")

target = "default payment next month"

# Basic information
print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nTARGET DISTRIBUTION:")
print(df[target].value_counts())

print("\nTARGET PERCENTAGES:")
print(df[target].value_counts(normalize=True) * 100)


# ============================================================
# 2. DATA QUALITY INVESTIGATION
# ============================================================

print("\n" + "=" * 60)
print("DATA QUALITY INVESTIGATION")
print("=" * 60)

print("\nEDUCATION VALUE COUNTS:")
print(df["EDUCATION"].value_counts().sort_index())

print("\nMARRIAGE VALUE COUNTS:")
print(df["MARRIAGE"].value_counts().sort_index())

print("\nPAYMENT STATUS COUNTS:")

for col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
    print(f"\n{col}:")
    print(df[col].value_counts().sort_index())

# Check negative bill amounts
bill_columns = [f"BILL_AMT{i}" for i in range(1, 7)]

print("\nNEGATIVE BILL AMOUNTS:")
print((df[bill_columns] < 0).sum())


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

os.makedirs("results", exist_ok=True)

print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Chart 1: Default distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x=target)

plt.title("Credit Card Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("results/default_distribution.png")
plt.close()


# Chart 2: Default rate by repayment status
default_by_payment = df.groupby("PAY_0")[target].mean() * 100

plt.figure(figsize=(9, 5))

default_by_payment.plot(kind="bar")

plt.title("Default Rate by Most Recent Repayment Status")
plt.xlabel("Repayment Status (PAY_0)")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/default_by_payment.png")
plt.close()


# Chart 3: Default rate by age group
df["AGE_GROUP"] = pd.cut(
    df["AGE"],
    bins=[20, 30, 40, 50, 60, 80],
    labels=["21-30", "31-40", "41-50", "51-60", "61-79"]
)

default_by_age = (
    df.groupby("AGE_GROUP", observed=False)[target].mean() * 100
)

plt.figure(figsize=(8, 5))

default_by_age.plot(kind="bar")

plt.title("Default Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/default_by_age.png")
plt.close()

print("\nEDA CHARTS SAVED SUCCESSFULLY.")


# ============================================================
# 4. PREPARE FEATURES AND TRAIN-TEST SPLIT
# ============================================================

X = df.drop(
    columns=["ID", target, "AGE_GROUP"],
    errors="ignore"
)

y = df[target]

print("\nFEATURES SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING SAMPLES:", len(X_train))
print("TESTING SAMPLES:", len(X_test))


# ============================================================
# 5. BASELINE MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("BASELINE MODEL COMPARISON")
print("=" * 60)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():

    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc
    })

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ============================================================
# 6. CLASS IMBALANCE EXPERIMENT
# ============================================================

print("\n" + "=" * 60)
print("BALANCED MODELS EXPERIMENT")
print("=" * 60)

balanced_models = {
    "Balanced Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Balanced Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Balanced Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

for name, model in balanced_models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(
        precision_score(y_test, y_pred, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, y_pred, zero_division=0), 4
    ))
    print("F1-score:", round(
        f1_score(y_test, y_pred, zero_division=0), 4
    ))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# ============================================================
# 7. DECISION TREE DEPTH AND OVERFITTING EXPERIMENT
# ============================================================

print("\n" + "=" * 60)
print("DECISION TREE DEPTH EXPERIMENT")
print("=" * 60)

depth_results = []

for depth in [2, 3, 5, 7, 10, 15, None]:

    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    tree.fit(X_train, y_train)

    train_pred = tree.predict(X_train)
    test_pred = tree.predict(X_test)

    depth_results.append({
        "Max Depth": str(depth),
        "Train Accuracy": accuracy_score(y_train, train_pred),
        "Test Accuracy": accuracy_score(y_test, test_pred),
        "Train F1": f1_score(y_train, train_pred, zero_division=0),
        "Test F1": f1_score(y_test, test_pred, zero_division=0)
    })

depth_df = pd.DataFrame(depth_results)

print(depth_df.to_string(index=False))

depth_df.to_csv(
    "results/tree_depth_experiment.csv",
    index=False
)


# ============================================================
# 8. FEATURE IMPORTANCE ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

balanced_rf = balanced_models["Balanced Random Forest"]

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": balanced_rf.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 MOST IMPORTANT FEATURES:")
print(feature_importance.head(10).to_string(index=False))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Features for Credit Default Prediction")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("results/feature_importance.png")
plt.close()

feature_importance.to_csv(
    "results/feature_importance.csv",
    index=False
)


# ============================================================
# 9. OVERSAMPLING AND UNDERSAMPLING EXPERIMENT
# ============================================================

print("\n" + "=" * 60)
print("SAMPLING METHODS EXPERIMENT")
print("=" * 60)

train_data = X_train.copy()
train_data["target"] = y_train

majority = train_data[train_data["target"] == 0]
minority = train_data[train_data["target"] == 1]

# Oversampling
minority_over = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

over_data = pd.concat([majority, minority_over])

# Undersampling
majority_under = resample(
    majority,
    replace=False,
    n_samples=len(minority),
    random_state=42
)

under_data = pd.concat([majority_under, minority])

sampling_data = {
    "Oversampling": over_data,
    "Undersampling": under_data
}

for name, data in sampling_data.items():

    X_sample = data.drop(columns=["target"])
    y_sample = data["target"]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_sample, y_sample)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(
        precision_score(y_test, y_pred, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, y_pred, zero_division=0), 4
    ))
    print("F1-score:", round(
        f1_score(y_test, y_pred, zero_division=0), 4
    ))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# ============================================================
# 10. BIAS ANALYSIS BY SEX
# ============================================================

print("\n" + "=" * 60)
print("BIAS ANALYSIS BY SEX")
print("=" * 60)

bias_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

bias_model.fit(X_train, y_train)

for sex in [1, 2]:

    mask = X_test["SEX"] == sex

    y_group = y_test[mask]
    predictions = bias_model.predict(X_test[mask])

    print(f"\nSEX = {sex}")
    print(f"Accuracy: {accuracy_score(y_group, predictions):.4f}")
    print(f"Precision: {precision_score(y_group, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_group, predictions, zero_division=0):.4f}")
    print(f"F1-score: {f1_score(y_group, predictions, zero_division=0):.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_group, predictions))


# ============================================================
# 11. FEATURE GROUP EXPERIMENTS
# ============================================================

print("\n" + "=" * 60)
print("FEATURE GROUP EXPERIMENTS")
print("=" * 60)

repayment_features = [
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
]

demographic_features = [
    "SEX", "AGE", "EDUCATION", "MARRIAGE"
]

feature_groups = {
    "All Features": X.columns.tolist(),

    "Repayment Status Only": repayment_features,

    "Without Repayment Status": [
        c for c in X.columns if c not in repayment_features
    ],

    "Without Demographics": [
        c for c in X.columns if c not in demographic_features
    ],

    "Demographics Only": demographic_features
}

group_results = []

for name, features in feature_groups.items():

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train[features], y_train)

    predictions = model.predict(X_test[features])
    probabilities = model.predict_proba(X_test[features])[:, 1]

    group_results.append({
        "Feature Group": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

group_df = pd.DataFrame(group_results)

print(group_df.to_string(index=False))

group_df.to_csv(
    "results/feature_group_experiments.csv",
    index=False
)


# ============================================================
# 12. CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("CROSS VALIDATION")
print("=" * 60)

cv_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    cv_model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

print("F1 Scores:", cv_scores)
print("Mean F1:", round(cv_scores.mean(), 4))
print("Standard Deviation:", round(cv_scores.std(), 4))


# ============================================================
# 13. BILL AMOUNTS AND PREVIOUS PAYMENTS EXPERIMENT
# ============================================================

print("\n" + "=" * 60)
print("BILL AND PAYMENT EXPERIMENTS")
print("=" * 60)

bill_features = [f"BILL_AMT{i}" for i in range(1, 7)]
payment_features = [f"PAY_AMT{i}" for i in range(1, 7)]

financial_groups = {
    "Bill Amounts Only": bill_features,

    "Previous Payments Only": payment_features,

    "Bills + Payments": bill_features + payment_features,

    "Bills + Payments + Credit Limit": (
        bill_features + payment_features + ["LIMIT_BAL"]
    )
}

financial_results = []

for name, features in financial_groups.items():

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train[features], y_train)

    predictions = model.predict(X_test[features])
    probabilities = model.predict_proba(X_test[features])[:, 1]

    financial_results.append({
        "Feature Group": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

financial_df = pd.DataFrame(financial_results)

print(financial_df.to_string(index=False))

financial_df.to_csv(
    "results/financial_feature_experiments.csv",
    index=False
)


# ============================================================
# 14. CREDIT LIMIT SEGMENTATION
# ============================================================

print("\n" + "=" * 60)
print("CREDIT LIMIT SEGMENTATION")
print("=" * 60)

df["Credit Limit Group"] = pd.qcut(
    df["LIMIT_BAL"],
    q=5,
    duplicates="drop"
)

credit_groups = df.groupby(
    "Credit Limit Group",
    observed=False
)[target].agg(
    Customers="count",
    Defaults="sum",
    Default_Rate="mean"
)

credit_groups["Default_Rate"] *= 100

print(credit_groups)

credit_groups.to_csv(
    "results/credit_limit_segmentation.csv"
)

plt.figure(figsize=(9, 5))

credit_groups["Default_Rate"].plot(kind="bar")

plt.title("Default Rate by Credit Limit Group")
plt.xlabel("Credit Limit Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("results/default_by_credit_limit.png")
plt.close()


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PROJECT EXECUTION COMPLETED")
print("=" * 60)

print("All experiments and visualizations have been completed.")
print("Results are saved in the 'results' folder.")
