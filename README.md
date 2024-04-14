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
