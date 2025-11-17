from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import cross_val_score


# may move this elsewhere
def get_cross_validation_results(xgb_classifier, X_train, y_train):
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
        "recall_scores": recall_scores,
        "avg_recall": recall_scores.mean(),
        "f1_scores": f1_scores,
        "avg_f1": f1_scores.mean()
    }

    return results
    # # Perform 5-fold cross-validation for recall
    # print("Recall scores for each fold:", recall_scores)
    # print("Average recall score:", recall_scores.mean())

    # # Perform 5-fold cross-validation for F1 score
    # f1_scores = cross_val_score(xgb_classifier, X_train, y_train, cv=5, scoring='f1')
    # print("\nF1 scores for each fold:", f1_scores)
    # print("Average F1 score:", f1_scores.mean())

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
def conf_matrix(y_test, y_predict):
    cm = confusion_matrix(y_test, y_predict)
    return cm