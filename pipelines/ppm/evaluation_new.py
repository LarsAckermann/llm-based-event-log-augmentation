import typing
import os

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


from evaluation import evaluation


def create_plot(plot_df: pd.DataFrame):
    print(plot_df)
    metrics = plot_df['metric'].unique()
    runs = plot_df['run'].unique()
    all_approaches = plot_df['approach'].unique().tolist()

    color_palette = sns.color_palette(n_colors=len(all_approaches))
    palette = {}
    for color, approach in zip(color_palette, all_approaches):
        palette[approach] = color
    sns.set_theme()

    sns.set_theme()
    fig, axs = plt.subplots(nrows=1, ncols=2, sharex=True, figsize=(10, 5))
    #axs[0].set_title('Original event log')
    for i, metric in enumerate(metrics):
        data_df = plot_df[plot_df['metric'] == metric]
        sns.barplot(data=data_df, x='run', y='score', hue='approach', ax=axs[i])
        axs[i].set_title(metric)
    plt.xlabel('Relation')

    plt.tight_layout()
    #self.plot = fig

    #g = sns.FacetGrid(data_df, col='metric', col_wrap=3)
    #g.map_dataframe(sns.barplot(), x="run", y="score", hue="approach", palette=palette)
    #g.add_legend()
    #g.set_xlabels('Augmentation Factor', fontsize=14)
    #g.set_ylabels('Value', fontsize=14)

    #sns.move_legend(g, "upper left", bbox_to_anchor=(.55, .45), title='Approach')

    plt.tight_layout()
    plt.show()


def run_evaluate(output_dir: str, approaches: typing.List[str]):
    runs = ['scarce', 'aug_1.5', 'base']
    columns = ['run', 'approach', 'metric', 'score']

    labeled_file = os.path.join(output_dir, 'true_result.csv')

    data = {}
    for run in runs:
        scores_per_approach = {}
        for approach in approaches:
            prediction_file = os.path.join(output_dir, run, approach, 'result.csv')
            scores_per_approach[approach] = evaluation.evaluate(
                    labeled_file=labeled_file,
                    prediction_file=prediction_file,
            metrics=['Accuracy', 'F1Score'])
        data[run] = scores_per_approach

    # Create plot
    lines = []
    for run in data.keys():
        for approach in data[run].keys():
            for metric in data[run][approach].keys():
                lines.append([run, approach, metric, data[run][approach][metric]])
    data_df = pd.DataFrame(lines, columns=columns)

    create_plot(data_df)

    print(data_df)



    pass


run_evaluate(r'D:\LLM_Experiments\first_test\output', ['Buksh', 'Pasquadibisceglie', 'Theis'])