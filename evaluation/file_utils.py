import re
import os
import typing


def get_augmented_files_from_directory(directory: str) -> typing.List[str]:
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    augmented_files = [f for f in files if f.startswith('train_aug')]
    return augmented_files


def extract_augmentation_method_from_file_name(filename: str) -> str:
    """
        Extracts the arbitrary string part from a filename of the form 'train_aug_<arbitrary_string>_1.5.xes'.
        Args:
            filename (str): The filename to extract the arbitrary string part from.
        Returns:
            str: The extracted arbitrary string part.
        """
    pattern = r'train_aug_([^_]+)_\d+\.\d+\.xes'
    match = re.search(pattern, filename)

    if match:
        return match.group(1)
    else:
        raise ValueError(f'Filename {filename} does not match the expected format.')


def extract_augmentation_factor_from_file_name(filename: str) -> float:
    """
        Extracts the augmentation factor from a filename of the form 'train_aug_<aug_method>_<aug_factor>.xes'.
        Args:
            filename (str): The filename to extract the augmentation factor from.
        Returns:
            float: The extracted augmentation factor.
        """
    pattern = r'train_aug_([^_]+)_(\d+\.\d+)\.xes'
    match = re.search(pattern, filename)

    if match:
        return float(match.group(2))
    else:
        raise ValueError(f'Filename {filename} does not match the expected format.')
