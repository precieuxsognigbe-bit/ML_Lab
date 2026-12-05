from dataclasses import dataclass
from typing import List

@dataclass
class ExperimentConfig:
    target: str
    features: List[str]
    problem_type: str
    test_size: float = 0.20
    random_state: int = 42
    models: List[str] = None
