from xgboost import XGBClassifier
import joblib


# Final XGBoost classifier with tuned hyperparameters
def train_and_evaluate_xgb_model(X_train, y_train, X_test):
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

    # Use the trained XGBoost model to predict labels for the test set
    y_predict = xgb_classifier.predict(X_test)

    return xgb_classifier, y_predict

# 
def save_model_outputs(xgb_classifier, scaler, model_path, scaler_path):
    joblib.dump(xgb_classifier, model_path)
    joblib.dump(scaler, scaler_path)