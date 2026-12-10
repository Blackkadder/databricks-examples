"""A minimal training, inference, and monitoring API for a synthetic demo."""

from .config import load_search_space
from .pipeline import InferencePipeline, TrainingResult, train
from .monitoring import evaluate_monitoring, reference_profile

__all__ = [
    "InferencePipeline",
    "TrainingResult",
    "evaluate_monitoring",
    "load_search_space",
    "reference_profile",
    "train",
]
