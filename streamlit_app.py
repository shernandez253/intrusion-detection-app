import streamlit as st
import matplotlib.pyplot as plt
from src.data_preprocessing import (
    load_dataset, 
    split_features_labels, 
    encode_features, 
    standardize_features,
    split_training_testing_sets
)
from src.visualizations import (
    display_confusion_matrix, 
    display_bar_plot, 
    display_roc_curve, 
    display_precision_recall
)
from src.dataset_analysis import display_dataset_distribution, plot_correlation_heatmap
from src.model_evaluation import get_cross_validation_results, evaluate_model
from src.model_training import train_and_evaluate_xgb_model, save_model_outputs


st.title("Sparta Intrusion Detection")

# Load dataset
intrusion_df = load_dataset('data/cybersecurity_intrusion_data.csv')

# Seperate features and target labels
X, y = split_features_labels(intrusion_df)

# Dataset Analysis
st.header("Dataset Analysis")

tab1, tab2 = st.tabs(["Distribution", "Correlation Heatmap"])

with tab1:
    tab1.write("Distribution of Network Activity")
    fig1 = display_dataset_distribution(y)
    st.pyplot(fig1)

with tab2:
    tab2.write("Heatmap")
    fig2 = plot_correlation_heatmap(intrusion_df)
    st.pyplot(fig2)

# # Show class distribution to check dataset balance
# display_dataset_distribution(y)

# # Display heatmap correlation to understand feature relationships
# plot_correlation_heatmap(intrusion_df)

# Encode categorical features
X_encoded, ct = encode_features(X)

# Split training set (80%) and test set (20%)
test_size = 0.2
random_state = 1
X_train, X_test, y_train, y_test = split_training_testing_sets(X_encoded, y, test_size, random_state)

# Standardize numerical columns
num_col_indices = [11, 12, 13, 15]
X_train, X_test, scaler = standardize_features(X_train, X_test, num_col_indices)

# Train the XGBoost classifier and get predicted labels
xgb_classifier, y_predict = train_and_evaluate_xgb_model(X_train, y_train, X_test)

# Train the XGBoost classifier and get predicted labels
metrics_results = evaluate_model(y_test, xgb_classifier.predict(X_test))
st.divider()

# Cross Validation Results
st.header("XGBoost Cross Validation Results")
results = get_cross_validation_results(xgb_classifier, X_train, y_train)

st.subheader("Recall Scores")
st.write(results["recall_scores"])
st.write("Average Recall:", results["avg_recall"])

st.subheader("F1 Scores")
st.write(results["f1_scores"])
st.write("Average F1:", results["avg_f1"])

# Radio buttons
st.header("XGBoost Model Results")
option = st.radio(
    "Choose a visualization:",
    ["Confusion Matrix", "Bar Chart: Accuracy, Precision, Recall, F1", "ROC Curve", "Precision-Recall Curve"]
)

if option == "Confusion Matrix":
    st.pyplot(display_confusion_matrix(y_test, y_predict))
elif option == "Bar Chart: Accuracy, Precision, Recall, F1":
    st.pyplot(display_bar_plot(metrics_results))
elif option == "ROC Curve":
    st.pyplot(display_roc_curve(xgb_classifier, X_test, y_test))
else:
    st.pyplot(display_precision_recall(xgb_classifier, X_test, y_test))
