from executor.job_executor import JobExecutor

from itertools import permutations
import pandas as pd
import pm4py





if __name__ == '__main__':
    JOB_DIR = r'D:\LLM_Experiments\final\output\Sepsis\llm\GPT-4o\.jobs'

    executor = JobExecutor(JOB_DIR)
    print(executor._jobs_done)
    print(executor._jobs_failed)
    print(executor._jobs_waiting)
    executor.reload_execution_state()
    executor.run()