# Large Language Model based Event Log Augmentation for Predictive Business Process Monitoring

## Introduction 

### Setup
1. Clone this repository
2. Navigate inside the cloned folder
3. Create the conda environment by running `conda env create -f env.yaml`
4. Validate the installation by activating the environment (`conda activate llm-based-event-log-augmentation`)


### Change conda environment
`conda env update --name llm-based-event-log-augmentation --file env.yaml --prune`

### Create artificial event logs
To create artificial event logs based on the two process models, run main_log_creation.py.
Then in the folder data/logs/artificial the event logs are stored. In the two methods of main_log_creation.py 
several parameters can be adjusted according to your needs (e.g., number of traces, size of scarcity variant, max_iterations_of_loops etc.).
For the creation process seeds are set to ensure reproducibility.

If you want to change the logic of the process models, you have to navigate into evaluation/log_creation.
In the particular subfolders the following for files are relevant:
- create_log: The "Main Script" that coordinates the generation of scarce and full variant
- process_facts: Contains the name of all activities and the duration of activities (in seconds)
- long_term_log_creation: Creates an event log based on the full process model
- scarce_log_creation: Creates an event log based on the scarcity variant of the process model

### Run the predictive business process monitoring pipeline.
To run the predictive business process monitoring pipeline adapt the following command:

`python -m main_pbpm_evaluation --input_dir "D:\LLM_Experiments\input" --output_dir "D:\LLM_Experiments\output" --local --determinism`

- local: specifies whether it is runned on the server or locally
- determinsim: enables determinism mode (important, to ensure reproducible results, however the training is significantly slower)
- 
It is expected that the input dir contains the following files:
- full_event_log.xes
- train_scarce.xes

And the augmented files named in the scheme: train_aug_<factor>.xes, e.g.,
- train_aug_2.0.xes
- train_aug_1.2.xes

To successfully run the pipeline, you have to set the following constants in the main_pbpm_evaluation according to your system settings:
LOCAL_APPROACHES_WORKSPACE = r'D:/PBPM_Approaches'
SERVER_APPROACHES_WORKSPACE = r'/home/ai4-admin/workspace/'
SEED = 42



