import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Load dataset
def load_dataset(file):
    intrusion_df = pd.read_csv(file)
    intrusion_df = intrusion_df.drop('session_id', axis=1) # Drop the non-predictive ID column
    return intrusion_df

# Split features and labels
def split_features_labels(intrusion_df):
    X = intrusion_df.iloc[:,:-1].values
    y = intrusion_df.iloc[:, -1].values
    return X, y


# Encode Catagorical Features
def encode_features(X, catagorical_indicies=[1, 4, 7]):
    ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), catagorical_indicies)],
    remainder='passthrough'
    )
    X_encoded = np.array(ct.fit_transform(X))  # Apply the transformer and convert features to a Numpy array
    return X_encoded, ct

# Standardize numerical features
def standardize_features(X_train, X_test, num_col_indices=[11, 12, 13, 15]):
    sc = StandardScaler()
    X_train[:, num_col_indices] = sc.fit_transform(X_train[:, num_col_indices]) # Applied to selected numerical columns in training and test sets
    X_test[:, num_col_indices] = sc.transform(X_test[:, num_col_indices])
    return X_train, X_test, sc

# Splits the dataset into training and test sets
def split_training_testing_sets(X_encoded, y, test_size=0.2, random_state=1):
    return train_test_split(X_encoded, y, test_size=test_size, random_state=random_state)
    