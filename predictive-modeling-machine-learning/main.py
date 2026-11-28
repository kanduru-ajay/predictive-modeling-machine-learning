# ==================================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# Project: Student Performance Prediction
# Author: Your Name
# ==================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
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
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# Visualization style
sns.set_theme(style="whitegrid")

# Create output folder
os.makedirs("output", exist_ok=True)


# ==================================================
# STEP 1: LOAD DATASET
# ==================================================

print("\n===== STUDENT PERFORMANCE PREDICTION =====\n")

df = pd.read_csv("data/student_data.csv")

print("First Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ==================================================
# STEP 2: DATA PREPROCESSING
# ==================================================

print("\n===== DATA PREPROCESSING =====")

# Remove duplicate records
df = df.drop_duplicates()

# Handle missing numerical values
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

# Remove rows where target is missing
df = df.dropna(subset=["Result"])

# Convert target values into numerical format
df["Result"] = df["Result"].map({
    "Fail": 0,
    "Pass": 1
})

# Remove invalid target values
df = df.dropna(subset=["Result"])

df["Result"] = df["Result"].astype(int)

# Separate features and target
X = df.drop("Result", axis=1)
y = df["Result"]

print("\nProcessed Dataset:")
print(df.head())

print("\nTarget Distribution:")
print(y.value_counts())


# ==================================================
# STEP 3: SPLIT DATA INTO TRAINING AND TESTING
# ==================================================

print("\n===== TRAIN TEST SPLIT =====")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==================================================
# STEP 4: CREATE MACHINE LEARNING MODELS
# ==================================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )
}


# ==================================================
# STEP 5: TRAIN AND EVALUATE MODELS
# ==================================================

results = []
trained_models = {}
roc_data = {}

print("\n===== MODEL TRAINING =====")

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predict test results
    y_pred = model.predict(X_test)

    # Predict probabilities for ROC curve
    y_probability = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_test, y_probability)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    trained_models[name] = model

    roc_data[name] = y_probability

    print("Accuracy:", round(accuracy, 3))
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("ROC AUC:", round(auc, 3))


# ==================================================
# STEP 6: COMPARE MODEL PERFORMANCE
# ==================================================

results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")

print(results_df.to_string(index=False))

# Save model comparison
results_df.to_csv(
    "output/model_comparison.csv",
    index=False
)

# Select best model based on F1 Score
best_model_name = results_df.sort_values(
    by="F1 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# ==================================================
# STEP 7: CONFUSION MATRIX
# ==================================================

y_best_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_best_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")

plt.tight_layout()

plt.savefig("output/confusion_matrix.png")
plt.close()


# ==================================================
# STEP 8: MODEL COMPARISON CHART
# ==================================================

comparison_plot = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]

comparison_plot.plot(
    kind="bar",
    figsize=(11, 6),
    colormap="viridis"
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig("output/model_comparison.png")
plt.close()


# ==================================================
# STEP 9: ROC CURVE
# ==================================================

plt.figure(figsize=(8, 6))

for name, probabilities in roc_data.items():

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.2f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()

plt.tight_layout()

plt.savefig("output/roc_curve.png")
plt.close()


# ==================================================
# STEP 10: FEATURE IMPORTANCE
# ==================================================

# Random Forest provides feature importance values

rf_model = trained_models["Random Forest"]

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 5))

sns.barplot(
    x=importance.values,
    y=importance.index,
    hue=importance.index,
    palette="viridis",
    legend=False
)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig("output/feature_importance.png")
plt.close()


# ==================================================
# STEP 11: CLASSIFICATION REPORT
# ==================================================

print("\n===== BEST MODEL CLASSIFICATION REPORT =====")

print("Selected Model:", best_model_name)

print(
    classification_report(
        y_test,
        y_best_pred,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0
    )
)


# ==================================================
# STEP 12: PREDICT FOR A NEW STUDENT
# ==================================================

print("\n===== NEW STUDENT PREDICTION =====")

new_student = pd.DataFrame(
    [[6, 85, 75, 80]],
    columns=X.columns
)

prediction = best_model.predict(new_student)

probability = best_model.predict_proba(
    new_student
)[0][1]

if prediction[0] == 1:
    result = "Pass"
else:
    result = "Fail"

print("Study Hours: 6")
print("Attendance: 85%")
print("Previous Marks: 75")
print("Assignment Score: 80")

print("\nPredicted Result:", result)

print(
    "Estimated Pass Probability:",
    round(probability * 100, 2), "%"
)


# ==================================================
# STEP 13: PROJECT SUMMARY
# ==================================================

print("\n===== PROJECT SUMMARY =====")

print("Total Records:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Models Trained:", len(models))

print("Best Model:", best_model_name)

print("\nGenerated files are available in the output folder.")

print("\n===== PROJECT COMPLETED SUCCESSFULLY =====")