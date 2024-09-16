import os
import shutil

def remove_trials_for_event_log_and_llm(input_event_log_dir: str, output_event_log_dir: str, llm: str):
    input_llm_dir = os.path.join(input_event_log_dir, llm)

    hpo_runs = os.listdir(input_llm_dir)

    for run in hpo_runs:
        input_hpo_dir = os.path.join(input_llm_dir, run)

        input_trials = [d for d in os.listdir(input_hpo_dir)
                        if os.path.isdir(os.path.join(input_hpo_dir, d))]

        output_llm_dir = os.path.join(output_event_log_dir, 'llm', llm)
        output_hpo_dir = os.path.join(output_llm_dir, run)

        output_trials = [d for d in os.listdir(output_hpo_dir)
                         if os.path.isdir(os.path.join(output_hpo_dir, d))]

        for trial in output_trials:
            if trial not in input_trials:
                shutil.rmtree(os.path.join(output_hpo_dir, trial))
                print(f'remove {trial}')





if __name__ == '__main__':
    all_llms = ['Claude', 'GPT-4', 'GPT-4o', 'Llama_3.1_405B', 'Qwen']
    event_logs = ['Form_Process', 'Helpdesk', 'Sepsis', 'Order_to_Cash_Process']

    for l in all_llms:
        for e in event_logs:
            remove_trials_for_event_log_and_llm(input_event_log_dir=fr'D:\LLM_Experiments\final_10\input\{e}',
                                                output_event_log_dir=fr'D:\LLM_Experiments\final_10\output\{e}',
                                                llm=l)
