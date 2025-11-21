# -------------------------------
# Imports
# -------------------------------
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -------------------------------
# Load Dataset
# -------------------------------
def load_dataset(file):
    """
    Load CSV dataset
    """
    raw_intrusion_df = pd.read_csv(file)
    return raw_intrusion_df


# -------------------------------
# Drop ID Column
# -------------------------------
def drop_id_col(raw_intrusion_df):
    """
    Remove non-predictive ID column(s).
    """
    # Drop any column with 'id' (case-insensitive) in its name
    for col in raw_intrusion_df:
        if 'id' in col.lower():
            raw_intrusion_df.drop(columns=[col], inplace=True)
    
    return raw_intrusion_df


# -------------------------------
# User Selected Columns to Drop
# -------------------------------
def drop_usr_selected_cols(cols_to_drop, intrusion_df):
    """
    Drop any additional user-selected columns
    """
    intrusion_df.drop(columns=cols_to_drop, inplace=True)

    return intrusion_df


# -------------------------------
# Split Features and Labels
# -------------------------------
def split_features_labels(intrusion_df):
    """
    Separate dataset into features (X) and target labels (y).
    """
    X = intrusion_df.iloc[:,:-1].values
    y = intrusion_df.iloc[:, -1].values
    return X, y


# -------------------------------
# Encode Categorical Features
# -------------------------------
def encode_features(X, intrusion_df):
    """
    Encode categorical columns using one-hot encoding.
    
    Parameters:
    - X: feature matrix
    - categorical_indices: list of column indices to encode
    """
    catagorical_cols = intrusion_df.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_indices = [intrusion_df.columns.get_loc(col) for col in catagorical_cols]
    

    ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), categorical_indices)],
    remainder='passthrough'
    )
    X_encoded = np.array(ct.fit_transform(X))  # Apply transformer and convert features to a Numpy array

    return X_encoded, ct


# -------------------------------
# Standardize Numerical Features
# -------------------------------
def standardize_features(X_train, X_test, intrusion_df):
    """
    Standardize selected numerical columns in training and test sets.
    """
    # Detect numeric columns that require standardization
    numeric_cols = intrusion_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols_to_scale = []

    for col in numeric_cols:
        col_range = intrusion_df[col].max() - intrusion_df[col].min()
        if col_range > 1:
            numeric_cols_to_scale.append(col)

    numeric_indices = [intrusion_df.columns.get_loc(col) for col in numeric_cols_to_scale]

    sc = StandardScaler()
    X_train[:, numeric_indices] = sc.fit_transform(X_train[:, numeric_indices]) # Applied to selected numerical columns in training and test sets
    X_test[:, numeric_indices] = sc.transform(X_test[:, numeric_indices])
    
    return X_train, X_test, sc


# -------------------------------
# Split Dataset into Training and Test Sets
# -------------------------------
def split_training_testing_sets(X_encoded, y, test_size=0.2, random_state=1):
    """
    Split dataset into training and test sets.
    """
    return train_test_split(X_encoded, y, test_size=test_size, random_state=random_state)