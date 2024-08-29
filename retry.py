from executor.job_executor import JobExecutor

from itertools import permutations
import pandas as pd
import pm4py





if __name__ == '__main__':
    JOB_DIR = r'D:\LLM_Experiments\eda_new\output\Sepsis\.jobs\2024-08-24_13-22-18_47605b14-f58e-461d-9ce8-6c9aaf7534c5'

    executor = JobExecutor(JOB_DIR)
    print(executor._jobs_done)
    print(executor._jobs_failed)
    print(executor._jobs_waiting)
    executor.reload_execution_state()
    executor.run()