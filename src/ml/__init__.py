"""
Machine learning and surrogate model training pipeline package.
"""
from src.ml.surrogate_trainer import train_surrogate_models, load_and_split_dataset
from src.ml.surrogate_trainer_multi_archetype import (
    train_surrogate_models as train_multi_archetype_surrogate_models,
    load_and_split_dataset as load_and_split_multi_archetype_dataset
)

__all__ = [
    "train_surrogate_models", 
    "load_and_split_dataset",
    "train_multi_archetype_surrogate_models",
    "load_and_split_multi_archetype_dataset"
]

