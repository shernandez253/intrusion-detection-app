# -------------------------------
# Imports
# -------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# -------------------------------
# Display Dataset Distribution
# -------------------------------
def display_dataset_distribution(y):
    """
    Plot the distribution of network activity classes (Normal vs. Attack).
    
    Parameters:
    - y: target labels array
    
    Returns:
    - fig: matplotlib figure object
    """
    fig, ax = plt.subplots()
    sns.countplot(x=y, ax=ax)
    plt.title(
        'Distribution of Network Activity',
        fontweight='bold',
        fontsize=16
    )

    # Add counts on top of bars
    for p in ax.patches:
        ax.text(
            p.get_x() + p.get_width()/2.,
            p.get_height() + 20,
            f'{int(p.get_height())}',
            ha='center',
            va='bottom'
        )

    # Customize x-axis labels and remove y-axis label
    ax.set_ylabel('')
    ax.set_xticks(ticks=[0, 1])
    ax.set_xticklabels(['Normal (0)', 'Attack (1)'], fontsize=12)

    # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 


# -------------------------------
# Plot Correlation Heatmap
# -------------------------------
def plot_correlation_heatmap(intrusion_df):
    """
    Compute and plot a correlation heatmap of encoded dataset features.
    
    Parameters:
    - intrusion_df: pandas DataFrame of the dataset
    
    Returns:
    - fig: matplotlib figure object
    """
    # Encode categorical features
    intrusion_encoded = pd.get_dummies(intrusion_df)

    # Compute correlation matrix
    corr_mtx = intrusion_encoded.corr()

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12,10))
    sns.heatmap(corr_mtx, fmt=".2f", annot=True, cmap="jet", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap - Encoded Features", fontsize=14)
    
     # Disabled plt.show(); Streamlit will render firgures in web app
    return fig 