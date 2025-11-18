# -------------------------------
# Imports
# -------------------------------
# Local modules
from src.data_preprocessing import (
    load_dataset, 
    split_features_labels, 
    encode_features, 
    standardize_features,
    split_training_testing_sets
)
from src.dataset_analysis import display_dataset_distribution, plot_correlation_heatmap
from src.model_evaluation import evaluate_model, display_cross_validation_results
from src.model_training import train_and_evaluate_xgb_model, save_model_outputs
from xgboost_visualizations import (
    display_confusion_matrix, 
    display_bar_plot, 
    display_roc_curve, 
    display_precision_recall
)


# -------------------------------
# Load & Prepare Dataset
# -------------------------------
# Load dataset
intrusion_df = load_dataset('data/cybersecurity_intrusion_data.csv')

# Seperate features and target labels
X, y = split_features_labels(intrusion_df)

## Encode categorical features
X_encoded, ct = encode_features(X)

# Split training set (80%) and test set (20%)
test_size = 0.2
random_state = 1
X_train, X_test, y_train, y_test = split_training_testing_sets(X_encoded, y, test_size, random_state)

# Standardize numerical columns
num_col_indices = [11, 12, 13, 15]
X_train, X_test, scaler = standardize_features(X_train, X_test, num_col_indices)


# -------------------------------
# Model Training & Evaluation
# -------------------------------
# Train the XGBoost classifier and get predicted labels
xgb_classifier, y_predict = train_and_evaluate_xgb_model(X_train, y_train, X_test)

# Evaluate model on test set
metrics_results = evaluate_model(y_test, xgb_classifier.predict(X_test))


# -------------------------------
# Save Model & Preprocessor
# -------------------------------
# Save the trained model and the scaler for future use
save_model_outputs(xgb_classifier, scaler, "models/xgb_model.pkl", "models/scaler.pkl")


# -------------------------------
# Visualization Functions (Disabled for Script)
# -------------------------------
# display_cross_validation_results(xgb_classifier, X_train, y_train)
# display_dataset_distribution(y)
# plot_correlation_heatmap(intrusion_df)
# display_confusion_matrix(y_test, y_predict)
# display_bar_plot(metrics_results)
# display_roc_curve(xgb_classifier, X_test, y_test)
# display_precision_recall(xgb_classifier, X_test, y_test)