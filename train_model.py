import os
import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocess import preprocess_data

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

DATA_PATH = "rti_dataset.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)

df_train, df_test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['Delay_Status']
)

print(f"Train: {len(df_train)} | Test: {len(df_test)}")

# ─────────────────────────────────────────────────────────────
# PREPROCESS
# ─────────────────────────────────────────────────────────────

X_train, y_train, encoders, maps = preprocess_data(
    df_train,
    is_train=True
)

X_test, y_test, _, _ = preprocess_data(
    df_test,
    is_train=False,
    encoders=encoders,
    maps=maps
)

# ─────────────────────────────────────────────────────────────
# XGBOOST
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("XGBOOST")
print("=" * 60)

scale_pos_weight = (
    (y_train == 0).sum()
    /
    (y_train == 1).sum()
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        tree_method='hist'
    ),
    param_grid={
        'n_estimators': [200, 400],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'gamma': [0, 0.1],
        'min_child_weight': [1, 3]
    },
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

xgb_model = grid.best_estimator_

print(f"Best Params : {grid.best_params_}")
print(f"Best CV F1  : {grid.best_score_:.4f}")

xgb_cv = cross_val_score(
    xgb_model,
    X_train,
    y_train,
    cv=cv,
    scoring='accuracy'
)

print(
    f"CV Accuracy : "
    f"{xgb_cv.mean()*100:.2f}% "
    f"(+/- {xgb_cv.std()*100:.2f}%)"
)

xgb_pred = xgb_model.predict(X_test)

xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred)

print(f"Test Accuracy : {xgb_acc*100:.2f}%")
print(f"Test F1       : {xgb_f1:.4f}")

print(
    "Confusion Matrix:\n",
    confusion_matrix(y_test, xgb_pred)
)

print(
    "Classification Report:\n",
    classification_report(
        y_test,
        xgb_pred,
        target_names=encoders['status'].classes_
    )
)

# ─────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION")
print("=" * 60)

lr_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

lr_cv = cross_val_score(
    lr_model,
    X_train,
    y_train,
    cv=cv,
    scoring='accuracy'
)

print(
    f"CV Accuracy : "
    f"{lr_cv.mean()*100:.2f}% "
    f"(+/- {lr_cv.std()*100:.2f}%)"
)

print(f"Test Accuracy : {lr_acc*100:.2f}%")
print(f"Test F1       : {lr_f1:.4f}")

print(
    "Confusion Matrix:\n",
    confusion_matrix(y_test, lr_pred)
)

print(
    "Classification Report:\n",
    classification_report(
        y_test,
        lr_pred,
        target_names=encoders['status'].classes_
    )
)

# ─────────────────────────────────────────────────────────────
# COMPARISON
# ─────────────────────────────────────────────────────────────

comparison = pd.DataFrame({
    "Model": ["XGBoost", "Logistic Regression"],
    "Accuracy": [
        round(xgb_acc * 100, 2),
        round(lr_acc * 100, 2)
    ],
    "F1 Score": [
        round(xgb_f1, 4),
        round(lr_f1, 4)
    ]
})

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(comparison)

# ─────────────────────────────────────────────────────────────
# SAVE BEST MODEL
# ─────────────────────────────────────────────────────────────

best_model = (
    xgb_model
    if xgb_acc >= lr_acc
    else lr_model
)

joblib.dump(
    best_model,
    f"{MODEL_DIR}/model.pkl"
)

joblib.dump(
    encoders,
    f"{MODEL_DIR}/encoders.pkl"
)

joblib.dump(
    maps,
    f"{MODEL_DIR}/maps.pkl"
)

print("\nBest model saved successfully.")
