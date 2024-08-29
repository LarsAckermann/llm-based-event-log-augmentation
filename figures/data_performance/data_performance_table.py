import pandas as pd
import typing
import os
from figures.data_performance.eda_data_performance import get_eda_performance, get_baseline_values
from figures.data_performance.llm_data_performance import get_llm_performance, get_llm_scores
from figures.data_performance.scarcity_performance import get_scarcity_performance, get_scarcity_scores
from metrics.data.data_metric import AbstractDataMetric
from metrics.data.prefix_suffix_metrics.prefix_metrics import PrefixF1Score, PrefixRecall, PrefixPrecision
from metrics.data.prefix_suffix_metrics.suffix_metrics import SuffixF1Score, SuffixRecall, SuffixPrecision
from metrics.data.trace_variant_metrics.trace_variant_f1_score import TraceVariantF1Score
from metrics.data.trace_variant_metrics.trace_variant_precision import TraceVariantPrecision
from metrics.data.trace_variant_metrics.trace_variant_recall import TraceVariantRecall


def collect_results(llm_output_dir: str,
                    eda_output_dir: str,
                    event_logs: typing.List[str],
                    llms: typing.List[str],
                    data_metrics: typing.List[AbstractDataMetric],
                    evaluation_dir: str):
    # scarcity_performance_df = get_scarcity_performance(output_dir=llm_output_dir, event_logs=event_logs,
    #                                                   data_metrics=data_metrics)
    # scarcity_performance_df.to_csv(os.path.join(evaluation_dir, 'scarcity_data_performance.csv'), encoding='utf8',
    #                               sep='\t')

    eda_performance_df = get_eda_performance(output_dir=eda_output_dir, event_logs=event_logs,
                                             data_metrics=data_metrics)
    eda_performance_df.to_csv(os.path.join(evaluation_dir, 'eda_data_performance.csv'), encoding='utf8', sep='\t')

    # llm_performance_df = get_llm_performance(output_dir=llm_output_dir, event_logs=event_logs, llms=llms,
    #                                         data_metrics=data_metrics)
    # llm_performance_df.to_csv(os.path.join(evaluation_dir, 'llm_data_performance.csv'), encoding='utf8', sep='\t')


def generate_table(scarcity_performance_df: pd.DataFrame, eda_performance_df: pd.DataFrame,
                   llm_performance_df: pd.DataFrame):
    scarcity_scores = get_scarcity_scores(scarcity_performance_df)
    eda_scores = get_baseline_values(eda_performance_df)
    llm_scores = get_llm_scores(llm_performance_df)

    columns = ['type', 'event_log', 'metric', 'aggregation', 'approach', 'value']
    # Create dataframe
    lines = []
    for event_log in eda_scores.keys():
        for metric in eda_scores[event_log].keys():
            for aggregation in eda_scores[event_log][metric].keys():
                lines.append(['Baseline', event_log, metric, aggregation, 'eda',
                              eda_scores[event_log][metric][aggregation]])
    eda_df = pd.DataFrame(lines, columns=columns)

    lines = []
    for event_log in llm_scores.keys():
        for llm in llm_scores[event_log].keys():
            for metric in llm_scores[event_log][llm].keys():
                for aggregation in llm_scores[event_log][llm][metric].keys():
                    lines.append(['LLM', event_log, metric, aggregation, llm,
                                  llm_scores[event_log][llm][metric][aggregation]])

    llm_df = pd.DataFrame(lines, columns=columns)

    print(scarcity_scores)

    lines = []
    for event_log in scarcity_scores.keys():
        for metric in scarcity_scores[event_log].keys():
            for aggregation in scarcity_scores[event_log][metric].keys():
                lines.append(['Baseline', event_log, metric, aggregation, 'scarcity',
                              scarcity_scores[event_log][metric][aggregation]])
    scarcity_df = pd.DataFrame(lines, columns=columns)

    data_df = pd.concat([eda_df, llm_df, scarcity_df], ignore_index=True)

    # vor dem pivotieren noch formattieren

    pivoted_data_df = data_df.pivot(index=['event_log', 'metric', 'aggregation'], columns=['type', 'approach'],
                                    values='value')

    latex_code = styled.to_latex(convert_css=True, hrules=True)

    return latex_code


EVENT_LOG_NAMES = {
    'Form_Process': 'Form management process',
    'Sepsis': 'Sepsis',
    'Helpdesk': 'Helpdesk',
    'Order_to_Cash_Process': 'Order to Cash Process'
}


def generate_latex_table(formatted_df: pd.DataFrame):
    formatted_df.replace({'event_log': EVENT_LOG_NAMES}, inplace=True)

    pivoted_data_df = formatted_df.pivot(index=['event_log', 'metric', 'aggregation'], columns=['type', 'approach'],
                                         values='value')
    pivoted_data_df = pivoted_data_df.sort_index(axis=1, level=['type', 'approach'], ascending=[False, False])

    styled = pivoted_data_df.style.format(precision=3)

    latex_code = styled.to_latex(convert_css=True, hrules=True)
    latex_list = latex_code.splitlines()
    new_latex_list = []
    for line in latex_list:
        if '\multirow[c]{18}{*}' in line:
            new_latex_list.append('\\midrule')
        new_latex_list.append(line)

    # Join the modified list back into a single string
    latex_new = '\n'.join(new_latex_list)

    latex_list = latex_new.splitlines()
    new_latex_list = []
    for line in latex_list:
        if '& \multirow[c]{2}{*}{Suffix F1 Score}' in line or '& \multirow[c]{2}{*}{Trace Variant F1 Score}' in line:
            new_latex_list.append('\cmidrule{2-10}')
        new_latex_list.append(line)

    # Join the modified list back into a single string
    latex_new = '\n'.join(new_latex_list)

    latex_new = latex_new.replace('llllllllll', 'llllllll|ll')
    latex_new = latex_new.replace('\multicolumn{5}{r}', '\multicolumn{5}{c|}')
    latex_new = latex_new.replace('\multicolumn{2}{r}', '\multicolumn{2}{c}')
    latex_new = latex_new.replace('LLM', '\\textbf{Large Language Models}')
    latex_new = latex_new.replace('Baseline', '\\textbf{Baselines}')

    latex_new = latex_new.replace('Llama_3.1_405B', 'Llama\_3.1')
    latex_new = latex_new.replace('metric', '')
    latex_new = latex_new.replace('aggregation', '')
    latex_new = latex_new.replace('approach', '')
    latex_new = latex_new.replace('type', '')
    latex_new = latex_new.replace('eda', '\\makecell{Easy Data Augmen- \\\\tation Baseline}')

    latex_new = latex_new.replace('event_log', '\\textbf{Event Log}')
    latex_new = latex_new.replace('scarcity', 'Scarcity Baseline')

    latex_new = latex_new.replace('Form management process',
                                  r'\multirow{9}{*}{\rotatebox[origin=c]{90}{Form Process management}}')
    latex_new = latex_new.replace('Helpdesk', r'\multirow{9}{*}{\rotatebox[origin=c]{90}{Helpdesk}}')
    latex_new = latex_new.replace('Sepsis', r'\multirow{9}{*}{\rotatebox[origin=c]{90}{Sepsis}}')
    latex_new = latex_new.replace('Order to Cash Process',
                                  r'\multirow{9}{*}{\rotatebox[origin=c]{90}{Order to Cash Process}}')

    print(latex_new)
    return latex_new


def bold_formatter(scarcity_reference, eda_reference, value, precision: int = 3):
    bold_faced = False
    underlined = False

    if round(value, precision) > round(scarcity_reference, precision):
        bold_faced = True
    if round(value, precision) > round(eda_reference, precision):
        underlined = True

    if bold_faced is True and underlined is True:
        faced = f"\\textbf{{{value:.{precision}f}}}"
        return f'\\underline{{{faced}}}'
    if bold_faced is True and underlined is False:
        return f"\\textbf{{{value:.{precision}f}}}"
    if bold_faced is False and underlined is True:
        return f"\\underline{{{value:.{precision}f}}}"
    if bold_faced is False and underlined is False:
        return f"\\num{{{value:.{precision}f}}}"


def create_formatted_dataframe_2(scarcity_scores, eda_scores, llm_scores, precision: int = 3):
    columns = ['type', 'event_log', 'metric', 'aggregation', 'approach', 'value']

    # Create dataframe
    lines = []
    for event_log in eda_scores.keys():
        for metric in eda_scores[event_log].keys():
            mean_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['mean'],
                                            eda_reference=eda_scores[event_log][metric]['mean'],
                                            value=eda_scores[event_log][metric]['mean'])

            min_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['min'],
                                           eda_reference=eda_scores[event_log][metric]['min'],
                                           value=eda_scores[event_log][metric]['min'])

            max_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['max'],
                                           eda_reference=eda_scores[event_log][metric]['max'],
                                           value=eda_scores[event_log][metric]['max'])

            std_rounded = round(eda_scores[event_log][metric]["std"], precision)

            formatted_mean = f'{mean_formatted}$\pm${std_rounded:.3f}'
            formatted_range = f'{min_formatted}$-${max_formatted}'

            lines.append(['Baseline', event_log, metric, 'mean', 'eda', formatted_mean])
            lines.append(['Baseline', event_log, metric, 'range', 'eda', formatted_range])

    for event_log in llm_scores.keys():
        for llm in llm_scores[event_log].keys():
            for metric in llm_scores[event_log][llm].keys():
                mean_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['mean'],
                                                eda_reference=eda_scores[event_log][metric]['mean'],
                                                value=llm_scores[event_log][llm][metric]['mean'])

                min_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['min'],
                                               eda_reference=eda_scores[event_log][metric]['min'],
                                               value=llm_scores[event_log][llm][metric]['min'])

                max_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['max'],
                                               eda_reference=eda_scores[event_log][metric]['max'],
                                               value=llm_scores[event_log][llm][metric]['max'])

                std_rounded = round(llm_scores[event_log][llm][metric]["std"], precision)

                formatted_mean = f'{mean_formatted}$\pm${std_rounded:.3f}'
                formatted_range = f'{min_formatted}$-${max_formatted}'

                lines.append(['LLM', event_log, metric, 'mean', llm, formatted_mean])
                lines.append(['LLM', event_log, metric, 'range', llm, formatted_range])

    for event_log in scarcity_scores.keys():
        for metric in scarcity_scores[event_log].keys():
            mean_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['mean'],
                                            eda_reference=eda_scores[event_log][metric]['mean'],
                                            value=scarcity_scores[event_log][metric]['mean'])

            min_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['min'],
                                           eda_reference=eda_scores[event_log][metric]['min'],
                                           value=scarcity_scores[event_log][metric]['min'])

            max_formatted = bold_formatter(scarcity_reference=scarcity_scores[event_log][metric]['max'],
                                           eda_reference=eda_scores[event_log][metric]['max'],
                                           value=scarcity_scores[event_log][metric]['max'])

            std_rounded = round(scarcity_scores[event_log][metric]["std"], precision)

            formatted_mean = f'{mean_formatted}$\pm${std_rounded:.3f}'
            formatted_range = f'{min_formatted}$-${max_formatted}'

            lines.append(['Baseline', event_log, metric, 'mean', 'scarcity', formatted_mean])
            lines.append(['Baseline', event_log, metric, 'range', 'scarcity', formatted_range])

    formatted_df = pd.DataFrame(lines, columns=columns)

    return formatted_df


def create_formatted_dataframe(scarcity_scores, eda_scores, llm_scores, precision: int = 3):
    columns = ['type', 'event_log', 'metric', 'aggregation', 'approach', 'value']

    # Create dataframe
    lines = []
    for event_log in eda_scores.keys():
        for metric in eda_scores[event_log].keys():
            mean_rounded = round(eda_scores[event_log][metric]["mean"], precision)
            std_rounded = round(eda_scores[event_log][metric]["std"], precision)
            min_rounded = round(eda_scores[event_log][metric]["min"], precision)
            max_rounded = round(eda_scores[event_log][metric]["max"], precision)

            formatted_mean = f'{mean_rounded:.3f}$\pm${std_rounded:.3f}'
            formatted_range = f'{min_rounded:.3f}$-${max_rounded:.3f}'

            lines.append(['Baseline', event_log, metric, 'mean', 'eda', formatted_mean])
            lines.append(['Baseline', event_log, metric, 'range', 'eda', formatted_range])

    for event_log in llm_scores.keys():
        for llm in llm_scores[event_log].keys():
            for metric in llm_scores[event_log][llm].keys():
                mean_rounded = round(llm_scores[event_log][llm][metric]["mean"], precision)
                std_rounded = round(llm_scores[event_log][llm][metric]["std"], precision)
                min_rounded = round(llm_scores[event_log][llm][metric]["min"], precision)
                max_rounded = round(llm_scores[event_log][llm][metric]["max"], precision)

                formatted_mean = f'{mean_rounded:.3f}$\pm${std_rounded:.3f}'
                formatted_range = f'{min_rounded:.3f}$-${max_rounded:.3f}'

                lines.append(['LLM', event_log, metric, 'mean', llm, formatted_mean])
                lines.append(['LLM', event_log, metric, 'range', llm, formatted_range])

    for event_log in scarcity_scores.keys():
        for metric in scarcity_scores[event_log].keys():
            mean_rounded = round(scarcity_scores[event_log][metric]["mean"], precision)
            std_rounded = round(scarcity_scores[event_log][metric]["std"], precision)
            min_rounded = round(scarcity_scores[event_log][metric]["min"], precision)
            max_rounded = round(scarcity_scores[event_log][metric]["max"], precision)

            formatted_mean = f'{mean_rounded:.3f}$\pm${std_rounded:.3f}'
            formatted_range = f'{min_rounded:.3f}$-${max_rounded:.3f}'

            lines.append(['Baseline', event_log, metric, 'mean', 'scarcity', formatted_mean])
            lines.append(['Baseline', event_log, metric, 'range', 'scarcity', formatted_range])

    formatted_df = pd.DataFrame(lines, columns=columns)

    return formatted_df


def create_table_simple(data: pd.DataFrame, event_logs: typing.List[str]) -> str:
    lines = []
    for event_log in event_logs:
        scores = aggregate_values(data=data, event_log=event_log)
        for aggregation in scores.keys():
            for llm, metric in scores[aggregation].keys():
                lines.append([event_log, llm, aggregation, metric, scores[aggregation][(llm, metric)]])

    flattened_data_df = pd.DataFrame(lines, columns=['event_log', 'llm', 'aggregation', 'metric', 'value'])
    pivoted_data_df = flattened_data_df.pivot(index=['event_log', 'metric', 'aggregation'], columns=['llm'],
                                              values='value')

    styled = pivoted_data_df.style.format(precision=3)

    latex_code = styled.to_latex(convert_css=True, hrules=True)
    print(latex_code)


def get_mean_cell_value(data: pd.DataFrame, llm: str, metric: str, precision: int = 3):
    filtered_df = data[(data['llm'] == llm) & (data['metric'] == metric)]

    mean = filtered_df['value'].mean()
    std = filtered_df['value'].std()

    mean_rounded = round(mean, precision)
    std_rounded = round(std, precision)

    return f'{mean_rounded:.3f}$\pm${std_rounded:.3f}'


def get_range_value(data: pd.DataFrame, llm: str, metric: str, precision: int = 3):
    filtered_df = data[(data['llm'] == llm) & (data['metric'] == metric)]

    max_value = filtered_df['value'].max()
    min_value = filtered_df['value'].min()

    max_value_rounded = round(max_value, precision)
    min_value_rounded = round(min_value, precision)

    return f'{min_value_rounded:.3f}$-${max_value_rounded:.3f}'


def create_table_compact(llm_data: pd.DataFrame, scarcity_data: pd.DataFrame, eda_data: pd.DataFrame,
                         event_logs: typing.List[str], llms: typing.List[str], metrics: typing.List[str]) -> str:
    lines = []
    for event_log in event_logs:
        filtered_data_df = llm_data[llm_data['event_log'] == event_log]

        for llm in llms:
            for metric in metrics:
                mean_cell = get_mean_cell_value(filtered_data_df, llm, metric)
                range_cell = get_range_value(filtered_data_df, llm, metric)

                lines.append([event_log, llm, 'mean', metric, mean_cell])
                lines.append([event_log, llm, 'range', metric, range_cell])

    for event_log in event_logs:
        for metric in metrics:
            filtered_data_df = eda_data[(eda_data['event_log'] == event_log) & (eda_data['metric'] == metric)]

    columns = ['eda', 'event_log', 'training_size', 'run', 'repetition', 'augmentation_factor',
               'metric', 'value']

    flattened_data_df = pd.DataFrame(lines, columns=['event_log', 'llm', 'aggregation', 'metric', 'value'])
    pivoted_data_df = flattened_data_df.pivot(index=['event_log', 'metric', 'aggregation'], columns=['llm'],
                                              values='value')

    styled = pivoted_data_df.style.format(precision=3)

    latex_code = styled.to_latex(convert_css=True, hrules=True)
    print(latex_code)

    return latex_code


if __name__ == '__main__':
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    all_llms = ['Claude', 'GPT-4', 'GPT-4o', 'Llama_3.1_405B', 'Qwen']
    all_event_logs = ['Form_Process', 'Helpdesk', 'Sepsis', 'Order_to_Cash_Process']

    test_llms = ['Claude', 'GPT-4']
    test_event_logs = ['Form_Process', 'Sepsis']

    # all_results = pd.read_csv(r'D:\all_data_metric_results.csv', encoding='utf8', sep='\t')
    data_metrics_name = [TraceVariantRecall.get_name(), TraceVariantPrecision.get_name(),
                         TraceVariantF1Score.get_name(),
                         PrefixRecall.get_name(), PrefixPrecision.get_name(), PrefixF1Score.get_name(),
                         SuffixRecall.get_name(), SuffixPrecision.get_name(), SuffixF1Score.get_name()]

    data_metrics = [TraceVariantRecall, TraceVariantPrecision,
                    TraceVariantF1Score,
                    PrefixRecall, PrefixPrecision, PrefixF1Score,
                    SuffixRecall, SuffixPrecision, SuffixF1Score]

    # collect_results(llm_output_dir=r'D:\LLM_Experiments\final_10\output', eda_output_dir=r'D:\LLM_Experiments\eda_new\output',
    #                event_logs=all_event_logs, llms=all_llms,
    #                data_metrics=data_metrics, evaluation_dir=r'D:\\')
    # exit(-1)

    EVALUATION_DIR = r'D:\\'
    eda_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'eda_data_performance.csv'), encoding='utf8', sep='\t')
    scarcity_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'scarcity_data_performance.csv'), encoding='utf8', sep='\t')
    llm_df = pd.read_csv(os.path.join(EVALUATION_DIR, 'llm_data_performance.csv'), encoding='utf8', sep='\t')

    scarcity_scores = get_scarcity_scores(scarcity_df)
    eda_scores = get_baseline_values(eda_df)
    llm_scores = get_llm_scores(llm_df)

    generate_latex_table(create_formatted_dataframe_2(scarcity_scores, eda_scores, llm_scores))

    # generate_table(scarcity_performance_df=scarcity_df, eda_performance_df=eda_df, llm_performance_df=llm_df)

    exit(-1)

    plot_barplot(all_results)
    exit(-1)
    create_table_compact(all_results, all_event_logs, all_llms, data_metrics)
    exit(-1)

    total_results_df = collect_performance(output_dir=r'D:\LLM_Experiments\final_10\output',
                                           event_logs=all_event_logs,
                                           llms=all_llms,
                                           data_metrics=[TraceVariantRecall, TraceVariantPrecision, TraceVariantF1Score,
                                                         PrefixRecall, PrefixPrecision, PrefixF1Score,
                                                         SuffixRecall, SuffixPrecision, SuffixF1Score])
    total_results_df.to_csv(r'D:\all_data_metric_results.csv', encoding='utf8', sep='\t')
    print(total_results_df)

    exit(-1)

    data_df = collect_performance_for_event_log_and_llm(
        output_event_log_dir=r'D:\LLM_Experiments\final_10\output\Sepsis',
        llm='Claude',
        data_metric=TraceVariantF1Score)
    data_df['event_log'] = 'Sepsis'

    print(data_df)

    print(aggregate_values(data=data_df, event_log='Sepsis'))
