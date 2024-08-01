import argparse
import os
import typing
import pandas as pd
import pm4py
import yaml
import shutil
import seaborn as sns

from creator.groundtruth_creator import PredictionTask, TimeUnit, SimpleGroundTruthFileCreator
from creator.sample_creator import PrefixCreator
from executor.job import Job
from executor.job_executor import JobExecutor
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMAccuracy, PBPMF1Score
from model.approach import Approach
from pathlib import Path
import matplotlib.pyplot as plt

from executor.determinism_mode import DeterminismMode, ReproducibilityMode
from splitting.splitter.time_splitter import TimeSplitter


def extract_runs_meta_data(title: str):
    print(title)
    parts = title.split('_')
    aug_factor = parts[3]
    temperature = parts[5]
    history = parts[-1]

    return aug_factor, temperature, history


def plot_black_box_evaluation(event_log_result_dir: str, metric: AbstractPBPMMetric):
    lines = []
    llm_dir = os.path.join(event_log_result_dir, 'llm')
    llm_models = os.listdir(llm_dir)

    for llm_model in llm_models:
        llm_model_dir = os.path.join(llm_dir, llm_model)
        runs = os.listdir(llm_model_dir)
        if '.jobs' in runs:
            runs.remove('.jobs')

        labels_df = pd.read_csv(os.path.join(event_log_result_dir, 'true_result.csv'), sep='\t')

        for run in runs:
            run_dir = os.path.join(llm_model_dir, run)
            trials = os.listdir(run_dir)
            # trials.remove('.jobs')

            for trial in trials:
                aug_factor, temperature, history = extract_runs_meta_data(trial)

                trial_dir = os.path.join(run_dir, trial)
                approaches = [d for d in os.listdir(trial_dir)
                              if os.path.isdir(os.path.join(trial_dir, d))]

                for approach in approaches:
                    approach_dir = os.path.join(trial_dir, approach)
                    if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                        value = metric.calculate(ground_truths=labels_df,
                                                 predictions=predictions_df)
                        lines.append([llm_model, run, trial, aug_factor, temperature, history, approach, value])

    plot_df = pd.DataFrame(lines,
                           columns=['llm', 'run', 'trial', 'aug_factor', 'temperature', 'history', 'approach',
                                    'value'])

    sns.set_theme()
    g = sns.FacetGrid(plot_df, col='approach', col_wrap=4,
                      height=4)

    g.map_dataframe(sns.barplot, x='llm', y='value', palette='viridis')

    g.add_legend()  # Fügt eine Legende hinzu
    g.set_axis_labels("Large Language Model", metric.get_name())

    # Collect scarce and base scores
    base_dir = os.path.join(event_log_result_dir, 'base')
    base_approaches = os.listdir(base_dir)

    base_scores = {a: 0.0 for a in base_approaches}

    for appr in base_approaches:
        base_appr_dir = os.path.join(base_dir, appr)
        predictions_df = pd.read_csv(os.path.join(base_appr_dir, 'result.csv'), sep='\t')
        base_scores[appr] = metric.calculate(ground_truths=labels_df,
                                             predictions=predictions_df)

    print(base_scores)
    scarce_dir = os.path.join(event_log_result_dir, 'scarce')
    scarce_approaches = os.listdir(scarce_dir)

    scarce_scores = {a: 0.0 for a in scarce_approaches}

    for appr in scarce_approaches:
        scarce_appr_dir = os.path.join(scarce_dir, appr)
        predictions_df = pd.read_csv(os.path.join(scarce_appr_dir, 'result.csv'), sep='\t')
        scarce_scores[appr] = metric.calculate(ground_truths=labels_df,
                                               predictions=predictions_df)

    print(scarce_scores)
    # Funktion, um Linien und Beschriftungen zu jedem Facet hinzuzufügen
    print(g.col_names)
    for ax, col_name in zip(g.axes.flat, g.col_names):
        # Zeichne eine rote gestrichelte Linie bei y=0.5 und füge Beschriftung hinzu
        ax.axhline(y=base_scores[col_name], color='red', ls='--', lw=2)
        ax.text(0.90, base_scores[col_name] + 0.05, 'base {:.2f}'.format(base_scores[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='red')

        # Zeichne eine blaue gestrichelte Linie bei y=0.3 und füge Beschriftung hinzu
        ax.axhline(y=scarce_scores[col_name], color='blue', ls='--', lw=2)
        ax.text(0.90, scarce_scores[col_name] + 0.05, 'scarce {:.2f}'.format(scarce_scores[col_name]),
                transform=ax.get_yaxis_transform(), ha='right', va='center', color='blue')

    plt.suptitle("Sepsis Process")
    plt.subplots_adjust(top=0.9)

    plt.tight_layout()
    plt.show()


import numpy as np

import matplotlib.pyplot as plt

def method():
    plt.rcParams["image.cmap"] = 'inferno'

    df = pd.DataFrame(
        [[3, 0, 0, 8, 3, 78, 0, 4, 1, 1],
         [np.nan, 0, 0, 9, 1, 80, 0, 4, 1, 1]],
        columns=["cccatalog", "covid19_japan", "disease_sh", "jupyter_server",
                 "jupyyerhub", "open_fec", "request_baskets", "restler_demo",
                 "worklog", "age_of_empires"],
        index=["state-machine", "hand-written"],
        dtype=float)
    styler = df.style \
        .background_gradient(axis=None, cmap=None, gmap=-np.log(df.values + 1), vmin=-5.5) \
        .highlight_null(props="background-color:white; color:white;") \
        .format(precision=0, na_rep="") \
        .format_index(escape="latex", axis=1) \
        .applymap_index(lambda
                            v: "rotatebox:{90}--rwrap--latex; transform: rotate(-90deg) translateX(-32px); height:100px; max-width:25px",
                        axis=1)
    print(styler.to_latex(
        convert_css=True, hrules=True, position_float="centering",
        caption="Switching to Hypothesis' state-machines made.",
    ))


if __name__ == '__main__':
    method()
    exit(-1)
    plot_black_box_evaluation(event_log_result_dir=r'D:\LLM_Experiments\final\output\Sepsis',
                              metric=PBPMF1Score)
