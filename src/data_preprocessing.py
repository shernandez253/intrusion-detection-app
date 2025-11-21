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
    intrusion_df = pd.read_csv(file)
    return intrusion_df

# -------------------------------
# Drop ID Column
# -------------------------------
def drop_id_col(intrusion_df):
    """
    Remove non-predictive ID column.
    """
    intrusion_df = intrusion_df.drop('session_id', axis=1) # Drop the non-predictive ID column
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
def encode_features(X, catagorical_indicies=[1, 4, 7]):
    """
    Encode categorical columns using one-hot encoding.
    
    Parameters:
    - X: feature matrix
    - categorical_indices: list of column indices to encode
    """
    ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), catagorical_indicies)],
    remainder='passthrough'
    )
    X_encoded = np.array(ct.fit_transform(X))  # Apply transformer and convert features to a Numpy array
    return X_encoded, ct


# -------------------------------
# Standardize Numerical Features
# -------------------------------
def standardize_features(X_train, X_test, num_col_indices):
    """
    Standardize selected numerical columns in training and test sets.
    """
    sc = StandardScaler()
    X_train[:, num_col_indices] = sc.fit_transform(X_train[:, num_col_indices]) # Applied to selected numerical columns in training and test sets
    X_test[:, num_col_indices] = sc.transform(X_test[:, num_col_indices])
    return X_train, X_test, sc


# -------------------------------
# Split Dataset into Training and Test Sets
# -------------------------------
def split_training_testing_sets(X_encoded, y, test_size=0.2, random_state=1):
    """
    Split dataset into training and test sets.
    """
    return train_test_split(X_encoded, y, test_size=test_size, random_state=random_state)