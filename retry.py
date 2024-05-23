from executor.job_executor import JobExecutor

JOB_DIR = r'D:\LLM_Experiments\validation\output\Form_Process\.jobs'

executor = JobExecutor(JOB_DIR)
print(executor._jobs_done)
print(executor._jobs_failed)
print(executor._jobs_waiting)
