import pandas as pd
import typing
import os
import re
import seaborn as sns
import matplotlib.pyplot as plt

from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


# train_0.05_aug_1.08_temp_0.006095422258958427_hist_no











def plot_history_effect(data_df: pd.DataFrame):
    data_with_history = data_df[data_df['history'] == True]
    data_without_history = data_df[data_df['history'] == False]

    sns.set_theme()
    sns.barplot(data_df, x='event_log', y='gain', hue='history')
    plt.tight_layout()
    plt.show()


    print(len(data_with_history))
    print(len(data_without_history))

def plot_augmentation_factor(data_df: pd.DataFrame):
    sns.set_theme()
    #g = sns.FacetGrid(data_df, col='event_log', col_wrap=2,
    #                  height=4)
    #g.map_dataframe(sns.scatterplot, x='augmentation_factor', y='gain', hue='history', size='temperature', palette='viridis')
    #g.map(sns.regplot, x='augmentation_factor', y='gain', scatter=False, color='red')
    # Definieren Sie eine Funktion, die sowohl den Scatterplot als auch die Regressionsgerade zeichnet
    # Definieren Sie eine Funktion, die sowohl den Scatterplot als auch die Dichteschätzung zeichnet
    def scatter_with_kde(data, x, y, **kwargs):
        #cmap = sns.cubehelix_palette(start=s, light=1, as_cmap=True)
        sns.scatterplot(data=data, x=x, y=y, **kwargs)
        sns.regplot(
            data=data_df, x="augmentation_factor", y="gain",
            scatter=False, truncate=False, order=2, color=".2", x_bins=(1.0, 2.0, 0.25),
        )


    g = sns.FacetGrid(data_df, col='event_log', col_wrap=2, height=4, sharex=True, sharey=False)
    g.map_dataframe(scatter_with_kde, x='augmentation_factor', y='gain', hue='history', palette='viridis')


    plt.tight_layout()
    plt.show()




if __name__ == '__main__':

    readed_results_df = pd.read_csv(fr'D:\all_results_black_box.csv', encoding='utf-8', sep='\t')
    print(len(readed_results_df))
    exit(-1)
    plot_augmentation_factor(readed_results_df)
    exit(-1)
    plot_history_effect(readed_results_df)

    exit(-1)

