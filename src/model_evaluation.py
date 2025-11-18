from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import cross_val_score


# Cross Validations to compare to actual model results
def get_cross_validation_results(xgb_classifier, X_train, y_train):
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

# 
def evaluate_model(y_test, y_predict):
    metrics_results = [
        accuracy_score(y_test, y_predict),
        precision_score(y_test, y_predict),
        recall_score(y_test, y_predict),
        f1_score(y_test, y_predict)
    ]
    return metrics_results

# moved... redundant?
# def conf_matrix(y_test, y_predict):
#     cm = confusion_matrix(y_test, y_predict)
#     return cm