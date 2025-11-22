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
# Drop ID Column (demo)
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


# --------------------------------
# Drop Selected Columns (user)
# --------------------------------
def drop_usr_selected_cols(cols_to_drop, intrusion_df):
    """
    Drop any additional user-selected columns
    """
    intrusion_df.drop(columns=cols_to_drop, inplace=True)

    return intrusion_df


# ------------------------------------
# Split Features and Labels (demo)
# ------------------------------------
def split_features_labels(intrusion_df):
    """
    Separate dataset into features (X) and target labels (y).
    """
    X = intrusion_df.iloc[:,:-1].values
    y = intrusion_df.iloc[:, -1].values

    return X, y


# -------------------------------------
# Split Features and Labels (user)
# -------------------------------------
def split_features_labels_user(intrusion_df, target_column_name):
    """
    Separate dataset into features (X) and target labels (y).
    """
    # target_index = intrusion_df.columns.get_loc(target_column_name)
    # y = intrusion_df.iloc[:, target_index]
    if target_column_name not in intrusion_df:
        raise ValueError(f"Target column '{target_column_name}' not found in dataframe.")
    
    X = intrusion_df.drop(columns=[target_column_name])
    y = intrusion_df[target_column_name]

    return X, y


# ------------------------------------------------------------
# Detect Categorical Columns that Require One Hot Encoding
# ------------------------------------------------------------
def cat_cols_to_encode(intrusion_df):
    """
    Identify categorical columns that require one-hot encoding.
    """
    # Get all categorical columns
    cat_cols = intrusion_df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Get their column indices
    cat_indices = [intrusion_df.columns.get_loc(col) for col in cat_cols]
    
    return cat_indices


# -------------------------------
# Encode Categorical Features
# -------------------------------
def encode_features(X, cat_indices):
    """
    Encode categorical columns using one-hot encoding.
    """
    ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), cat_indices)],
    remainder='passthrough'
    )

    # Apply transformer and convert features to a Numpy array
    X_encoded = np.array(ct.fit_transform(X))  

    return X_encoded, ct


# -------------------------------------------------------
# Detect numeric columns that require standardization
# -------------------------------------------------------
def detect_num_cols_to_scale(intrusion_df):
    """
    Identify numeric columns that need standardization based on range.
    """
    # Get all numeric columns from the dataframe
    numeric_cols = intrusion_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols_to_scale = []

    # Loop through numeric columns; if the range is greater than 1 add to list for future standardization
    for col in numeric_cols:
        col_range = intrusion_df[col].max() - intrusion_df[col].min()
        if col_range > 1:
            numeric_cols_to_scale.append(col)

    # Get the column indices of the numeric columns to scale
    numeric_indices = [intrusion_df.columns.get_loc(col) for col in numeric_cols_to_scale]

    return numeric_indices


# ---------------------------------
# Standardize Numerical Features
# ---------------------------------
def standardize_features(X_train, X_test, numeric_indices):
    """
    Standardize selected numerical columns in training and test sets.
    """
    sc = StandardScaler()
    X_train[:, numeric_indices] = sc.fit_transform(X_train[:, numeric_indices]) # Applied to selected numerical columns in training and test sets
    X_test[:, numeric_indices] = sc.transform(X_test[:, numeric_indices])
    
    return X_train, X_test, sc


# --------------------------------------------
# Split Dataset into Training and Test Sets
# --------------------------------------------
def split_training_testing_sets(X_encoded, y, test_size=0.2, random_state=1):
    """
    Split dataset into training and test sets.
    """

    return train_test_split(X_encoded, y, test_size=test_size, random_state=random_state)