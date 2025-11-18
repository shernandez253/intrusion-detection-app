# -------------------------------
# Imports
# -------------------------------
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import cross_val_score


# -------------------------------
# Cross-Validation Results
# -------------------------------
def get_cross_validation_results(xgb_classifier, X_train, y_train):
    """
    Perform 5-fold cross-validation on the XGBoost classifier for accuracy, 
    precision, recall, and F1 score.

    Parameters:
    - xgb_classifier: trained XGBoost classifier
    - X_train: training features
    - y_train: training labels

    Returns:
    - results: dictionary containing individual fold scores and averages
    """
    accuracy_scores = cross_val_score(
        xgb_classifier,
        X_train, y_train,
        cv=5,
        scoring='accuracy'
    )
    precision_scores = cross_val_score(
        xgb_classifier,
        X_train, y_train,
        cv=5,
        scoring='precision'
    )
    recall_scores = cross_val_score(
        xgb_classifier,
        X_train, y_train,
        cv=5,
        scoring='recall'
    )
    f1_scores = cross_val_score(
        xgb_classifier, 
        X_train, y_train, 
        cv=5, 
        scoring='f1')
    
    results = {
        "accuracy_scores": accuracy_scores,
        "avg_accuracy": accuracy_scores.mean(),
        "precision_scores": precision_scores,
        "avg_precision": precision_scores.mean(),
        "recall_scores": recall_scores,
        "avg_recall": recall_scores.mean(),
        "f1_scores": f1_scores,
        "avg_f1": f1_scores.mean()
    }

    return results


# -------------------------------
# Evaluate Model on Test Set
# -------------------------------
def evaluate_model(y_test, y_predict):
    """
    Compute accuracy, precision, recall, and F1 score on test set predictions.

    Parameters:
    - y_test: true labels
    - y_predict: predicted labels

    Returns:
    - metrics_results: list of metric values in order [accuracy, precision, recall, f1]
    """
    metrics_results = [
        accuracy_score(y_test, y_predict),
        precision_score(y_test, y_predict),
        recall_score(y_test, y_predict),
        f1_score(y_test, y_predict)
    ]
    
    return metrics_results