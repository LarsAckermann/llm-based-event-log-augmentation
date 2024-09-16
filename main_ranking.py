import typing
import os
import pandas as pd

from metrics.pbpm.abstract_pbpm_metric import AbstractPBPMMetric
from metrics.pbpm.pbpm_metrics import PBPMF1Score

ALLOWED_AGGREGATIONS = ['min', 'max', 'avg']


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

def collect_performance(output_event_log_dir: str,
                        result_dir: str,
                        prediction_metric: AbstractPBPMMetric) -> typing.Dict[str, float]:
    # Extract approaches
    approaches = os.listdir(result_dir)

    true_labels_df = pd.read_csv(os.path.join(output_event_log_dir, 'true_result.csv'), encoding='utf-8', sep='\t')

    scores = {}
    for approach in approaches:
        approach_dir = os.path.join(result_dir, approach)
        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), encoding='utf8', sep='\t')

        scores[approach] = prediction_metric.calculate(ground_truths=true_labels_df,
                                                       predictions=predictions_df)
    return scores

def get_prediction_ranking_for_event_log(event_log_result_dir: str, llms_to_rank: typing.List[str],
                                         approaches: typing.List[str],
                                         metric: AbstractPBPMMetric,
                                         aggregation: str = 'avg'):
    assert aggregation in ALLOWED_AGGREGATIONS, f'Aggregation only allows values {ALLOWED_AGGREGATIONS} ' \
                                                f'but was {aggregation}'

    scarce_scores = collect_performance(output_event_log_dir=r'D:\LLM_Experiments\final\output\Form_Process',
                                        result_dir=os.path.join(r'D:\LLM_Experiments\final\output\Form_Process', 'scarce'),
                                        prediction_metric=metric)
    print(scarce_scores)

    common_llm_dir = os.path.join(event_log_result_dir, 'llm')

    labels_df = pd.read_csv(os.path.join(event_log_result_dir, 'true_result.csv'), sep='\t')

    lines = []
    for llm in llms_to_rank:
        llm_dir = os.path.join(common_llm_dir, llm)

        hpo_runs = os.listdir(llm_dir)
        if '.jobs' in hpo_runs:
            hpo_runs.remove('.jobs')

        for hpo_run in hpo_runs:
            hpo_run_dir = os.path.join(llm_dir, hpo_run)

            trials = os.listdir(hpo_run_dir)

            for trial in trials:
                trial_dir = os.path.join(hpo_run_dir, trial)

                for approach in approaches:
                    approach_dir = os.path.join(trial_dir, approach)
                    if os.path.exists(os.path.join(approach_dir, 'result.csv')):
                        predictions_df = pd.read_csv(os.path.join(approach_dir, 'result.csv'), sep='\t')

                        value = metric.calculate(ground_truths=labels_df,
                                                 predictions=predictions_df)

                        lines.append([
                            llm, hpo_run, trial, approach, value
                        ])

    result_df = pd.DataFrame(lines, columns=['llm', 'run', 'trial', 'approach', 'value'])
    result_df.to_csv(fr'D:\log_helpdesk.csv')
    result_df['scarce_value'] = result_df.apply(lambda x: scarce_scores[x['approach']], axis=1)
    result_df['gain'] = result_df['value'] - result_df['scarce_value']

    grouped_df = result_df.groupby(['trial'])[['gain']].mean()
    grouped_df['rank'] = grouped_df['gain'].rank(ascending=False, method='max')



    print(result_df)
    print(grouped_df)
    exit(-1)

    if aggregation == 'max':
        grouped_df = result_df.groupby(['approach', 'llm'])[['value']].max()
        grouped_df['rank'] = grouped_df.groupby('approach')['value'].rank(ascending=False, method='min')
        #print(grouped_df)
        average_rank_df = grouped_df.groupby('llm')['rank'].mean().reset_index()
        average_rank_df.columns = ['llm', 'average_rank']
        average_rank_df['final_rank'] = average_rank_df['average_rank'].rank(ascending=True, method='min')

        return average_rank_df
    if aggregation == 'min':
        grouped_df = result_df.groupby(['approach', 'llm'])[['value']].min()
        grouped_df['rank'] = grouped_df.groupby('approach')['value'].rank(ascending=False, method='min')
        average_rank_df = grouped_df.groupby('llm')['rank'].mean().reset_index()
        average_rank_df.columns = ['llm', 'average_rank']
        average_rank_df['final_rank'] = average_rank_df['average_rank'].rank(ascending=True, method='min')

        return average_rank_df
    if aggregation == 'avg':
        grouped_df = result_df.groupby(['approach', 'llm'])[['value']].mean()
        #print(grouped_df)
        grouped_df['rank'] = grouped_df.groupby('approach')['value'].rank(ascending=False, method='min')
        average_rank_df = grouped_df.groupby('llm')['rank'].mean().reset_index()
        average_rank_df.columns = ['llm', 'average_rank']
        average_rank_df['final_rank'] = average_rank_df['average_rank'].rank(ascending=True, method='min')

        return average_rank_df


if __name__ == '__main__':
    llms_all = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen', 'Llama_3.1_405B']
    llms_current = ['Claude', 'GPT-4', 'GPT-4o', 'Qwen']
    llms_now = ['GPT-4o']

    ranking_form_process = get_prediction_ranking_for_event_log(
        event_log_result_dir=r'D:\LLM_Experiments\final\output\Form_Process',
        llms_to_rank=llms_now,
        approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                    'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                    'SVM', 'Tax', 'Theis', 'XGBoost'],
        metric=PBPMF1Score,
        )
    exit(-1)


    print("Helpdesk Process")

    ranking_helpdesk = get_prediction_ranking_for_event_log(
        event_log_result_dir=r'D:\LLM_Experiments\final\output\Helpdesk',
        llms_to_rank=llms_now,
        approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                    'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                    'SVM', 'Tax', 'Theis', 'XGBoost'],
        metric=PBPMF1Score,
    )
    print(ranking_helpdesk)
    exit(-1)

    print("Sepsis Process")
    ranking_sepsis = get_prediction_ranking_for_event_log(
        event_log_result_dir=r'D:\LLM_Experiments\final\output\Sepsis',
        llms_to_rank=['Claude', 'GPT-4', 'GPT-4o', 'Llama_3.1_405B'],
        approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                    'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                    'SVM', 'Tax', 'Theis', 'XGBoost'],
        metric=PBPMF1Score,
    )
    print(ranking_sepsis)
    # New row to append
    new_row = {
        'llm': 'Qwen',
        'average_rank': 5.0,
        'final_rank': 5.0
    }

    exit(-1)

    # Append the new row
    ranking_sepsis = ranking_sepsis._append(new_row, ignore_index=True)
    print(ranking_sepsis)





    print("Form Process")
    ranking_form_process = get_prediction_ranking_for_event_log(event_log_result_dir=r'D:\LLM_Experiments\final\output\Form_Process',
                                         llms_to_rank=llms_all,
                                         approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                                                     'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                                                     'SVM', 'Tax', 'Theis', 'XGBoost'],
                                         metric=PBPMF1Score,
                                         )
    print(ranking_form_process)

    print("Order to Cash Process")
    ranking_order_to_cash = get_prediction_ranking_for_event_log(event_log_result_dir=r'D:\LLM_Experiments\final\output\Order_to_Cash_Process',
                                         llms_to_rank=llms_all,
                                         approaches=['Buksh', 'DecisionTree', 'GaussianNB', 'KNeighbors',
                                                     'LogisticRegression', 'Pasquadibisceglie', 'RandomForest',
                                                     'SVM', 'Tax', 'Theis', 'XGBoost'],
                                         metric=PBPMF1Score,
                                         )
    print(ranking_order_to_cash)





    # Total
    all_df = pd.concat([ranking_form_process, ranking_order_to_cash, ranking_sepsis, ranking_helpdesk], ignore_index=True)
    #print(all_df)

    all_grouped_df = all_df.groupby(['llm'])[['final_rank']].mean()
    #print(all_grouped_df)

    print('Total: ')
    all_grouped_df['rank'] = all_grouped_df['final_rank'].rank(ascending=True, method='min')
    print(all_grouped_df)






