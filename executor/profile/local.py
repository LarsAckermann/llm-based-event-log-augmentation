import executor.profile


class LocalProfile(executor.profile.AbstractProfile):

    def __init__(self, experiment_dir: str):
        super().__init__(experiment_dir)
        self._WORKSPACE_DIR = 'D:/Workspace/llm-augmentation-pbpm'
        self._APPROACH_DIR = 'D:/PBPM_Approaches'
        self._APPROACHES = {
            'Buksh': 'processtransformer/main.py',
            'Pasquadibisceglie': 'pasquadibisceglie/main.py',
            'Camargo': 'camargo/main.py',
            'Theis': 'theis/main.py',
            'Tax': 'tax/main.py',
            'Khan': 'khan/main.py',
            'Mauro': 'mauro/main.py'
        }
        self._DATASETS = {
            'BPIC15_1': 'D:/Data/Real_Life_Event_Logs/BPIC15_1.xes',
            'BPIC15_2': 'D:/Data/Real_Life_Event_Logs/BPIC15_2.xes',
            'BPIC15_3': 'D:/Data/Real_Life_Event_Logs/BPIC15_3.xes',
            'BPIC15_4': 'D:/Data/Real_Life_Event_Logs/BPIC15_4.xes',
            'BPIC15_5': 'D:/Data/Real_Life_Event_Logs/BPIC15_5.xes',
            'BPIC12': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2012.xes',
            'BPIC13_closed_problems': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2013_closed_problems.xes',
            'BPIC13_incidents': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2013_incidents.xes',
            'BPIC17': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2017.xes',
            'BPIC18': 'D:/Data/Real_Life_Event_Logs/BPI_Challenge_2018.xes',
            'Helpdesk': 'D:/Data/Real_Life_Event_Logs/Helpdesk.xes',
            'Hospital': 'D:/Data/Real_Life_Event_Logs/Hospital.xes',
            'NASA': 'D:/Data/Real_Life_Event_Logs/NASA.xes',
            'Sepsis': 'D:/Data/Real_Life_Event_Logs/Sepsis.xes'
        }
