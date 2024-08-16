import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

def plot_barplot(data_df: pd.DataFrame):
    sns.set_theme()
    g = sns.FacetGrid(data_df, col='event_log', row='metric',
                      height=4)

    g.map_dataframe(sns.barplot, x='llm', y='value', palette='viridis')

    plt.tight_layout()
    plt.show()