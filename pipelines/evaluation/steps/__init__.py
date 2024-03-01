import os

def get_augmentation_factors(result_dir: str):
    return [d for d in os.listdir(result_dir) if os.path.isdir(os.path.join(result_dir, d))]


def get_approaches(result_dir: str):
    base_dir = os.path.join(result_dir, '10')
    return [d for d in os.listdir(base_dir) if os.path.isdir(base_dir)]