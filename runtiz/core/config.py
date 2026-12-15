from dataclasses import dataclass


@dataclass
class RuntimeConfig:
    device: str = "cpu"
    max_workers: int = 2
    max_batch_size: int = 8
