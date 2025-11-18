# -------------------------------
# Imports
# -------------------------------
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, PrecisionRecallDisplay, RocCurveDisplay


# -------------------------------
# Display Confusion Matrix
# -------------------------------
def display_confusion_matrix(y_test, y_predict):
    """
    Create a heatmap visualization of the confusion matrix.

    Parameters:
    - y_test: true labels
    - y_predict: predicted labels

    Returns:
    - fig: matplotlib figure object
    """
    cm = confusion_matrix(y_test, y_predict)

    fig, ax = plt.subplots(figsize=(7, 6))
    # plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm, annot=True,
        fmt='d',
        cmap='viridis',
        xticklabels=['Normal (0)', 'Attack (1)'],
        yticklabels=['Normal (0)', 'Attack (1)'],
        ax=ax
    )

    #  Label axes and add title
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('Actual', fontsize=14)
    plt.title('Confusion Matrix Heatmap\nXGBoost Model', fontweight='bold', fontsize=16)

    # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 


# -------------------------------
# Display Bar Plot of Metrics
# -------------------------------
def display_bar_plot(metrics_results):
    """
    Create a bar plot to visualize key performance metrics: accuracy, precision, recall, F1.

    Parameters:
    - metrics_results: list of metric values [accuracy, precision, recall, F1]

    Returns:
    - fig: matplotlib figure object
    """
    fig, ax = plt.subplots()

    metrics_labels = ['accuracy', 'precision', 'recall', 'F1']
    bar_colors = ['tab:green', 'tab:purple', 'tab:pink', 'tab:orange']

    bars = ax.bar(metrics_labels, metrics_results, color=bar_colors)

    # Add numeric labels above bars
    for bar, score in zip(bars, metrics_results):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{score:.4f}", ha='center', va='bottom', fontsize=10)

    ax.set_ylim(0, 1.10)
    ax.set_ylabel('Model Metrics')
    ax.set_title('Supervised Mahine Model Classification Results')

    # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 
    

# -------------------------------
# Display ROC Curve
# -------------------------------
def display_roc_curve(xgb_classifier, X_test, y_test):
    """
    Plot the ROC curve for the XGBoost classifier.

    Parameters:
    - xgb_classifier: trained XGBoost model
    - X_test: test feature matrix
    - y_test: test labels

    Returns:
    - fig: matplotlib figure object
    """
    fig, ax = plt.subplots()
    RocCurveDisplay.from_estimator(xgb_classifier, X_test, y_test, ax=ax)
    ax.set_title('ROC Curve — Model Comparison')

    # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 


# -------------------------------
# Display Precision-Recall Curve
# -------------------------------
def display_precision_recall(xgb_classifier, X_test, y_test):
    """
    Plot the Precision-Recall curve for the XGBoost classifier.

    Parameters:
    - xgb_classifier: trained XGBoost model
    - X_test: test feature matrix
    - y_test: test labels

    Returns:
    - fig: matplotlib figure object
    """
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_estimator(xgb_classifier, X_test, y_test, ax=ax)
    ax.set_title('Precision-Recall Curve — Intrusion Detection')

    # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 