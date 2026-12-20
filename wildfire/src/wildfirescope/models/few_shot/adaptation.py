"""Few-shot protocol helpers; sampling should be performed by event-aware datasets."""


def validate_shot_count(shots: int) -> int:
    if shots < 1:
        raise ValueError("shots must be >= 1")
    return shots
