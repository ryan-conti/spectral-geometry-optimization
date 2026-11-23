from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StartFailure:
    start_index: int
    error_type: str
    message: str

    @classmethod
    def from_error(cls, start_index, error):
        return cls(start_index, type(error).__name__, str(error))

    def as_dict(self):
        return asdict(self)
