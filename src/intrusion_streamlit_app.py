import streamlit as st
import pandas as pd
from data_preprocessing import load_dataset, preprocess_data
from model_training import train_xgboost_model
from model_evaluation import evaluate_model
from visualizations import (
    display_dataset_distribution,
    display_bar_plot,
    display_confusion_matrix,
    display_roc_curve,
    display_precision_recall_curve
)

st.set_page_config(page_title="Intrusion Detection Dashboard", layout="wide")

st.title("🚨 Intrusion Detection System (IDS)")
st.write("This app allows you to train, evaluate, and visualize an IDS model using XGBoost.")

# Sidebar for user actions
st.sidebar.header("Navigation")
section = st.sidebar.radio("Go to:", ["Load Data", "Train Model", "Evaluate Model", "Visualizations"])

# ---- LOAD DATA ----
if section == "Load Data":
    st.subheader("Upload Dataset")
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        dataset = load_dataset(uploaded_file)
        st.write("✅ Dataset loaded successfully!")
        st.dataframe(dataset.head())
        st.session_state["dataset"] = dataset

# ---- TRAIN MODEL ----
elif section == "Train Model":
    if "dataset" not in st.session_state:
        st.warning("⚠️ Please load a dataset first.")
    else:
        st.subheader("Training Model")
        X_train, X_test, y_train, y_test = preprocess_data(st.session_state["dataset"])
        model = train_xgboost_model(X_train, y_train)
        st.session_state["model"] = model
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test
        st.success("✅ Model training complete!")

# ---- EVALUATE MODEL ----
elif section == "Evaluate Model":
    if "model" not in st.session_state:
        st.warning("⚠️ Please train the model first.")
    else:
        st.subheader("Model Evaluation")
        acc, prec, recall, f1 = evaluate_model(
            st.session_state["model"],
            st.session_state["X_test"],
            st.session_state["y_test"]
        )
        metrics_list = [acc, prec, recall, f1]
        st.write("### Performance Metrics")
        st.write({
            "Accuracy": acc,
            "Precision": prec,
            "Recall": recall,
            "F1 Score": f1
        })
        display_bar_plot(metrics_list)

# ---- VISUALIZATIONS ----
elif section == "Visualizations":
    if "dataset" not in st.session_state:
        st.warning("⚠️ Please load a dataset first.")
    else:
        st.subheader("Dataset & Model Visualizations")
        display_dataset_distribution(st.session_state["dataset"])
        if "model" in st.session_state:
            display_confusion_matrix(
                st.session_state["model"],
                st.session_state["X_test"],
                st.session_state["y_test"]
            )
            display_roc_curve(st.session_state["model"], st.session_state["X_test"], st.session_state["y_test"])
            display_precision_recall_curve(st.session_state["model"], st.session_state["X_test"], st.session_state["y_test"])
