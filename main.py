from src.dataset_analysis import display_dataset_distribution, plot_correlation_heatmap
from src.data_preprocessing import (
    load_dataset, 
    split_features_labels, 
    encode_features, 
    standardize_features,
    train_test_split
)
from src.model_evaluation import evaluate_model
from src.model_training import train_and_evaluate_xgb_model, save_model_outputs
from src.visualizations import (
    display_confusion_matrix, 
    display_bar_plot, 
    display_roc_curve, 
    display_precision_recall
)


# Load dataset
intrusion_df = load_dataset('data/cybersecurity_intrusion_data.csv')

X, y = split_features_labels(intrusion_df)

display_dataset_distribution(y)
plot_correlation_heatmap(intrusion_df)

X_encoded, ct = encode_features(X)

# Split training set (80%) and test set (20%)
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y)

xgb_classifier, y_predict = train_and_evaluate_xgb_model(X_train, y_train, X_test)
metrics_results = evaluate_model(y_test, xgb_classifier.predict(X_test))

display_confusion_matrix(y_test, y_predict)
display_bar_plot(metrics_results)
display_roc_curve(xgb_classifier, X_test, y_test)
display_precision_recall(xgb_classifier, X_test, y_test)