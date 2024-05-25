from executor.job_executor import JobExecutor

if __name__ == '__main__':
    JOB_DIR = r'D:\LLM_Experiments\validation\output\Form_Process\.jobs'

    executor = JobExecutor(JOB_DIR)
    print(executor._jobs_done)
    print(executor._jobs_failed)
    print(executor._jobs_waiting)

    executor.retry_failed_executions()