import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def display_dataset_distribution(y):
    # Plot the distribution of netowrk activity classes (Normal vs. Attack)
    sns.countplot(x=y)
    plt.title(
        'Distribution of Network Activity',
        fontweight='bold',
        fontsize=16
    )

    # Add counts on top of bars
    for p in plt.gca().patches:
        plt.text(
            p.get_x() + p.get_width()/2.,
            p.get_height() + 20,
            f'{int(p.get_height())}',
            ha='center',
            va='bottom'
        )

    # Remove y-axis label and add a descriptive detail
    plt.ylabel('')
    plt.xticks(ticks=[0, 1], labels=['Normal (0)', 'Attack (1)'], fontsize=12)
    plt.show()


def plot_correlation_heatmap(intrusion_df):
    intrusion_encoded = pd.get_dummies(intrusion_df)

    # Compute correlation matrix
    corr_mtx = intrusion_encoded.corr()

    # Plot correlation heatmap with numeric annotations
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_mtx, fmt=".2f", annot=True, cmap="jet", linewidths=0.5)
    plt.title("Correlation Heatmap - Encoded Features", fontsize=14)
    plt.show()