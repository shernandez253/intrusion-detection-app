# -------------------------------
# Imports
# -------------------------------
import joblib
from xgboost import XGBClassifier



# -------------------------------
# Train and Evaluate XGBoost Model
# -------------------------------
def train_and_evaluate_xgb_model(X_train, y_train, X_test):
    """
    Train an XGBoost classifier with tuned hyperparameters and predict test set labels.

    Parameters:
    - X_train: training feature matrix
    - y_train: training labels
    - X_test: test feature matrix

    Returns:
    - xgb_classifier: trained XGBoost model
    - y_predict: predicted labels for the test set
    """
    xgb_classifier = XGBClassifier(
        colsample_bytree=0.9,
        gamma=0.1,
        learning_rate=0.07,
        max_depth=4,
        min_child_weight=2,
        n_estimators=300,
        random_state=0,
        reg_alpha=0.1,
        reg_lambda=1,
        subsample=0.7
    )
    xgb_classifier.fit(X_train, y_train)

    # Predict labels for the test set
    y_predict = xgb_classifier.predict(X_test)

    return xgb_classifier, y_predict


# -------------------------------
# Save Trained Model and Scaler
# -------------------------------
def save_model_outputs(xgb_classifier, scaler, model_path, scaler_path):
    """
    Save the trained XGBoost classifier and the scaler for future use.

    Parameters:
    - xgb_classifier: trained XGBoost model
    - scaler: fitted scaler object
    - model_path: file path to save the model
    - scaler_path: file path to save the scaler
    """
    joblib.dump(xgb_classifier, model_path)
    joblib.dump(scaler, scaler_path)