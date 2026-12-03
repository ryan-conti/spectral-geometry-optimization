from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StartFailure:
    start_index: int
    error_type: str
    message: str
    stage: str | None = None

    @classmethod
    def from_error(cls, start_index, error, stage=None):
        return cls(start_index, type(error).__name__, str(error), stage)

    def as_dict(self):
        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }
