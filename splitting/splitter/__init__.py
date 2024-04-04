import typing


def get_partition(training_size: float, case_ids: typing.List[str], scaling_factor: float = 1.0) -> typing.Tuple[typing.List[str], typing.List[str]]:
    """
    Get a partition of case IDs for training and testing.

    :param training_size: The proportion of data to be used for training.
    :param case_ids: List of case IDs.
    :param scaling_factor: Scales the proportion of training data
    :return: Tuple of training and testing case IDs.
    """

    if not 0 < training_size < 1:
        raise ValueError(f'Training size should be within the range (0, 1) but was {training_size}')

    n_training_cases = int(training_size * len(case_ids))

    return case_ids[:n_training_cases], case_ids[n_training_cases:]