import executor.profile


class ServerProfile(executor.profile.AbstractProfile):

    def __init__(self, experiment_dir: str):
        super().__init__(experiment_dir)
        self._WORKSPACE_DIR = '/home/ai4-admin/workspace/llm-augmentation-pbpm'
        self._APPROACH_DIR = '/home/ai4-admin/workspace/'
        self._APPROACHES = {
            'Buksh': 'pbpm-processtransformer/main.py',
            'Pasquadibisceglie': 'pbpm-pasquadibisceglie/main.py',
            'Camargo': 'pbpm-camargo/main.py',
            'Theis': 'pbpm-theis/main.py',
            'Tax': 'pbpm-tax/main.py',
            'Khan': 'pbpm-khan/main.py',
            'Mauro': 'pbpm-mauro/main.py'
        }
        self._DATASETS = {
            'BPIC15_1': '',
            'BPIC15_2': '',
            'BPIC15_3': '',
            'BPIC15_4': '',
            'BPIC15_5': '',
            'BPIC12': '',
            'BPIC13_closed_problems': '',
            'BPIC13_incidents': '',
            'BPIC17': '',
            'BPIC18': '',
            'Helpdesk': '',
            'Hospital': '',
            'NASA': '',
            'Sepsis': ''
        }




