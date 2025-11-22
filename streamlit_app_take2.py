# -------------------------------
# Imports
# -------------------------------
# Third-party library imports
import io
import pandas as pd
import streamlit as st
from PIL import Image

# Local modules
from src.data_preprocessing import (
    load_dataset, 
    drop_id_col,
    drop_usr_selected_cols,
    split_features_labels, 
    split_features_labels_user,
    cat_cols_to_encode,
    encode_features, 
    detect_num_cols_to_scale,
    standardize_features,
    split_training_testing_sets
)
from src.dataset_analysis import display_dataset_distribution, plot_correlation_heatmap
from src.model_evaluation import get_cross_validation_results, evaluate_model
from src.model_training import train_and_evaluate_xgb_model, save_model_outputs
from src.xgboost_visualizations import (
    display_confusion_matrix, 
    display_bar_plot, 
    display_roc_curve, 
    display_precision_recall
)


# -------------------------------
# App Header & Branding
# -------------------------------
# Load logo
logo = Image.open("images/logo.png")
logo_width = 40

# Display main title
st.markdown(
            "<h1 style='text-align: center;'>Adaptive Machine Learning-Based Network Intrusion Detection System</h1>",
            unsafe_allow_html=True # Allows Streamlit to interpret raw HTML code
)

st.write()

# Columns for logo & subtitle
sub_col0, sub_col1, sub_col2 = st.columns([0.2, 0.1, 1])
with sub_col1:
    st.image(logo, width=logo_width)
with sub_col2:
    st.markdown(
        "<h4 style='text-align: left; font-style: italic; color: gray;'>Powered by Sparta Cybersecurity Defense</h4>",
        unsafe_allow_html=True
    )
    
st.divider()


# -------------------------------
# Dataset Selection (User Upload or Default)
# -------------------------------
ds_user_option = st.radio(
    "Choose Dataset to Upload:", 
    ("Upload your CSV file", "Use default dataset")
)

if ds_user_option == "Upload your CSV file":
    user_csv_file = st.file_uploader("Upload CSV file", type=["csv"])

    if user_csv_file is not None:
        try:
            # Decode bytes and read CSV safely
            raw_intrusion_df = pd.read_csv(io.StringIO(user_csv_file.getvalue().decode("utf-8")))
            st.success("✅ Your dataset has uploaded succesfully.")
        except Exception as e:
            raw_intrusion_df = None
            st.error(f"❌ Failed to read CSV: {e}")
    else:
        st.warning("⚠️ Please upload a CSV file to proceed or use the default dataset.")
        raw_intrusion_df = None
else:
    raw_intrusion_df = load_dataset('data/cybersecurity_intrusion_data.csv')
    st.info("Using default dataset.")

if raw_intrusion_df is None:
    st.stop() # Stop execution if no dataset is loaded

st.write()
st.divider()


# -------------------------------
# Raw Dataset Overview
# -------------------------------
st.write("Raw Dataset Preview:")

# st.dataframe(raw_intrusion_df.head())
with st.expander("Random Sample"):
    st.write(raw_intrusion_df.sample(15))
    
# -------------------------------
# Detect dataset toggle and clear old session if needed
# -------------------------------
if "prev_ds_option" not in st.session_state:
    st.session_state["prev_ds_option"] = ds_user_option  # initialize

if st.session_state["prev_ds_option"] != ds_user_option:
    # Clear session variables for the dataset that is now inactive
    if ds_user_option == "Upload your CSV file":
        st.session_state["default_intrusion_df"] = None
        st.session_state["default_dataset_cleaned"] = False
        st.session_state["default_ready_for_analysis"] = False
    else:
        st.session_state["user_intrusion_df"] = None
        st.session_state["user_dataset_cleaned"] = False
        st.session_state["user_ready_for_analysis"] = False

    st.session_state["prev_ds_option"] = ds_user_option


# ----------------------------------------------
# Drop ID-like Columns (Auto + Optional User)
# ----------------------------------------------

# Initialize session state variables if not already present
if "user_intrusion_df" not in st.session_state:
    st.session_state["user_intrusion_df"] = None
if "user_target_column" not in st.session_state:
    st.session_state["user_target_column"] = None
if "user_dataset_cleaned" not in st.session_state:
    st.session_state["user_dataset_cleaned"] = False
if "user_ready_for_analysis" not in st.session_state:
    st.session_state["user_ready_for_analysis"] = False

if "default_intrusion_df" not in st.session_state:
    st.session_state["default_intrusion_df"] = None
if "default_target_column" not in st.session_state:
    st.session_state["default_target_column"] = None
if "default_dataset_cleaned" not in st.session_state:
    st.session_state["default_dataset_cleaned"] = False
if "default_ready_for_analysis" not in st.session_state:
    st.session_state["default_ready_for_analysis"] = False

# 
if ds_user_option == "Upload your CSV file":
    st.header("Data Cleaning")
    
    # Target column selection
    target_column = st.selectbox("Select the target column:", raw_intrusion_df.columns)

    # Optional: columns to drop
    user_cols_to_drop = st.multiselect(
        "Optional: Select additional non-predictive columns to drop (e.g., ID, timestamp):",
        raw_intrusion_df.columns
    )

    # Add a button to signal that cleaning is done
    clean_btn = st.button("Clean Dataset")

    if clean_btn:
        intrusion_df = drop_usr_selected_cols(user_cols_to_drop, raw_intrusion_df)

        # Store processed dataset and target column in session state to persist across Streamlit reruns
        st.session_state["user_intrusion_df"] = intrusion_df
        st.session_state["user_target_column"] = target_column
        st.session_state["user_dataset_cleaned"] = True
        st.rerun()

else:
    # Default dataset auto-clean
    intrusion_df = drop_id_col(raw_intrusion_df)
    
    # Store processed dataset and target column in session state to persist across Streamlit reruns
    st.session_state["default_intrusion_df"] = intrusion_df
    st.session_state["default_target_column"] = "target_column_name_in_default"
    st.session_state["default_dataset_cleaned"] = True


if ds_user_option == "Upload your CSV file" and st.session_state["user_dataset_cleaned"] and not st.session_state["user_ready_for_analysis"]:
    st.success("Dataset cleaned successfully!")
    proceed = st.button("Continue to Analysis")
    if proceed:
        st.session_state["user_ready_for_analysis"] = True
        st.rerun()
elif ds_user_option == "Use default dataset" and st.session_state["default_dataset_cleaned"] and not st.session_state["default_ready_for_analysis"]:
    st.session_state["default_ready_for_analysis"] = True
    st.rerun()
        

st.write()
st.divider()


# -------------------------------
# Data Preprocessing
# -------------------------------
if st.session_state["user_ready_for_analysis"] or st.session_state["default_ready_for_analysis"]:
    if ds_user_option == "Upload your CSV file":
        intrusion_df = st.session_state["user_intrusion_df"]
    else:
        intrusion_df = st.session_state["default_intrusion_df"]

    try:
        # Seperate features and target labels
        if ds_user_option == "Upload your CSV file":
            X, y = split_features_labels_user(intrusion_df, st.session_state["user_target_column"])
        else:
            X, y = split_features_labels(intrusion_df)

        # Detect categorical columns that require One Hot Encoding
        cat_indices = cat_cols_to_encode(intrusion_df)

        # Encode categorical features
        X_encoded, ct = encode_features(X, cat_indices)

        # Split training set (80%) and test set (20%)
        test_size = 0.2
        random_state = 1
        X_train, X_test, y_train, y_test = split_training_testing_sets(X_encoded, y, test_size, random_state)

    except Exception as e:
        st.error(
        "⚠️ There was an error processing the dataset.\n"
        "Most likely, you have left a column that cannot be encoded (e.g., ID or mixed types), "
        "or you did not select the correct target column."
    )
        st.info("Please remove any non-predictive or ID-like columns and select the target column before continuing.")
        st.stop()

    # Detect numerical columns that require standardization
    numeric_indices = detect_num_cols_to_scale(intrusion_df)

    # Standardize numerical columns
    X_train, X_test, scaler = standardize_features(X_train, X_test, numeric_indices)


    # -------------------------------
    # Model Training & Evaluation
    # -------------------------------
    # Train the XGBoost classifier
    xgb_classifier, y_predict = train_and_evaluate_xgb_model(X_train, y_train, X_test)

    # Evaluate model on test set
    metrics_results = evaluate_model(y_test, xgb_classifier.predict(X_test))


    # -------------------------------
    # Dataset Analysis
    # -------------------------------
    st.header("Dataset Analysis")

    tab1, tab2 = st.tabs(["Correlation Heatmap", "Distribution"])

    with tab1:
        try:
            tab1.write("Heatmap")
            fig1 = plot_correlation_heatmap(intrusion_df)
            st.pyplot(fig1)
        except:
            st.info("Remove non-predictive columns to see heatmap.")

    with tab2:
        tab2.write("Distribution of Network Activity")
        try:
            fig2 = display_dataset_distribution(y)
            st.pyplot(fig2)
        except:
            st.info("Ensure y value is defined.")


    st.divider()


    # -------------------------------
    # XGBoost Model Results Visualization
    # -------------------------------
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


    # -------------------------------
    # Cross-Validation Results
    # -------------------------------
    results = get_cross_validation_results(xgb_classifier, X_train, y_train)

    cv_df = pd.DataFrame({
        "Fold 1": [results["accuracy_scores"][0], results["precision_scores"][0],
                results["recall_scores"][0], results["f1_scores"][0]],
        "Fold 2": [results["accuracy_scores"][1], results["precision_scores"][1],
                results["recall_scores"][1], results["f1_scores"][1]],
        "Fold 3": [results["accuracy_scores"][2], results["precision_scores"][2],
                results["recall_scores"][2], results["f1_scores"][2]],
        "Fold 4": [results["accuracy_scores"][3], results["precision_scores"][3],
                results["recall_scores"][3], results["f1_scores"][3]],
        "Fold 5": [results["accuracy_scores"][4], results["precision_scores"][4],
                results["recall_scores"][4], results["f1_scores"][4]],
        "Average": [results["avg_accuracy"], results["avg_precision"],
                    results["avg_recall"], results["avg_f1"]]
    }, index=["Accuracy", "Precision", "Recall", "F1 Score"])

    st.divider()

    st.header("XGBoost Cross Validation and Result Comparison")
    st.subheader("Cross-Validation Results")
    st.table(cv_df)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Comparison Bar Chart
    st.subheader("Comparison")
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    cross_avg = [
        results["avg_accuracy"],
        results["avg_precision"],
        results["avg_recall"],
        results["avg_f1"]
    ]

    model_results = [
        metrics_results[0],
        metrics_results[1],
        metrics_results[2],
        metrics_results[3]
    ]

    df = pd.DataFrame({
        "Metric": metrics,
        "Cross-Validation": cross_avg,
        "Model Results": model_results
    })

    st.bar_chart(df.set_index("Metric"), stack=False)
    st.divider()


    # -------------------------------
    # Actionable Summary for Users
    # -------------------------------
    st.header("Cybersecurity Analysis Briefing")

    # Dataset statistics
    num_records = len(intrusion_df)
    num_features = intrusion_df.shape[1]
    attack_count = sum(y) 
    normal_count = len(y) - attack_count

    st.subheader("Dataset Overview")
    st.write(f"Total records: {num_records}")
    st.write(f"Number of features: {num_features}")
    st.write(f"Normal events: {normal_count}")
    st.write(f"Potential attack events: {attack_count}")

    # Model-based summary
    attack_ratio = attack_count / num_records
    if attack_ratio > 0.1:
        st.warning(
            "⚠️ High proportion of events flagged as potential attacks. "
            "Immediate investigation is recommended."
        )
    else:
        st.success(
            "✅ Most network activity appears normal. Continue monitoring for unusual activity."
        )

    st.info(
        "This application proactively identifies potential network intrusions "
        "and provides actionable insights to support cybersecurity decision-making."
    )

    num_records = len(intrusion_df)
    num_features = intrusion_df.shape[1]
    attack_count = sum(y)
    normal_count = len(y) - attack_count
    attack_ratio = attack_count / num_records

    st.subheader("Dataset Summary")
    st.write(f"📊 Total records: {num_records}")
    st.write(f"📊 Number of features: {num_features}")
    st.write(f"✅ Normal events: {normal_count}")
    st.write(f"⚠️ Potential attack events: {attack_count} ({attack_ratio:.2%} of dataset)")


    # -------------------------------
    # Model Performance
    # -------------------------------
    st.subheader("Model Performance Summary")
    st.write(f"🔹 Accuracy: {metrics_results[0]:.2%}")
    st.write(f"🔹 Precision: {metrics_results[1]:.2%}")
    st.write(f"🔹 Recall: {metrics_results[2]:.2%}")
    st.write(f"🔹 F1 Score: {metrics_results[3]:.2%}")


    # -------------------------------
    # Confusion Matrix Insights
    # -------------------------------
    st.subheader("Confusion Matrix Insights")

    # Assuming y_test and y_predict are defined
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_predict).ravel()

    st.write(f"✅ True Positives (attacks correctly detected): {tp}")
    st.write(f"❌ False Positives (normal events flagged as attacks): {fp}")
    st.write(f"⚠️ False Negatives (missed attacks): {fn}")
    st.write(f"✅ True Negatives (normal events correctly ignored): {tn}")


    # -------------------------------
    # Risk Assessment
    # -------------------------------
    st.subheader("Risk Assessment & Recommendations")

    if attack_ratio > 0.1:
        st.warning(
            "⚠️ High proportion of events flagged as potential attacks. "
            "Immediate investigation is recommended."
        )
    else:
        st.success(
            "✅ Most network activity appears normal. Continue monitoring for unusual activity."
        )

    if fn > 0:
        st.info(
            f"⚠️ The model missed {fn} attack events (False Negatives). "
            "Consider reviewing these cases manually or improving monitoring rules."
        )

    if fp > 0:
        st.info(
            f"ℹ️ {fp} normal events were flagged as attacks (False Positives). "
            "These can be used to refine alert thresholds and reduce noise."
        )

    st.markdown(
        """
        ### Recommended Next Steps:
        1. Investigate flagged events immediately, especially high-confidence attacks.
        2. Review patterns in features that contributed to attacks (e.g., unusual IPs, timestamps).
        3. Adjust monitoring and alerting rules based on False Positives and False Negatives.
        4. Continuously feed new network logs to retrain and improve the model.
        """
    )