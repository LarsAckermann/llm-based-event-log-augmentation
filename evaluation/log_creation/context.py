import typing
import dataclasses


@dataclasses.dataclass
class ProcessInformation:
    role_mapping: typing.Dict[str, typing.List[str]]
    activity_role_mapping: typing.Dict[str, typing.List[str]]
    activity_durations: typing.Dict[str, float]
    timestamp_correction: typing.Any
    target_size: typing.Optional[int]