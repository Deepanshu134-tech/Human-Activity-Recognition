"""
Dataset configuration and download utilities for Human Activity Recognition.
Supports UCF101, HMDB51, Kinetics, and custom datasets.
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from config import DATASET_CONFIG, ACTIVITY_CLASSES


@dataclass
class DatasetConfig:
    """
    Configuration for a specific dataset.
    """
    name: str
    num_classes: int
    url: str
    description: str
    local_path: str = ""
    has_pose_extracted: bool = False
    activity_mapping: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_config(cls, dataset_name: str, base_path: str = "./data") -> "DatasetConfig":
        """
        Create configuration from predefined dataset configs.

        Args:
            dataset_name: Name of the dataset (ucf101, hmdb51, kinetics400)
            base_path: Base directory for datasets

        Returns:
            DatasetConfig instance
        """
        if dataset_name.lower() not in DATASET_CONFIG:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(DATASET_CONFIG.keys())}"
            )

        config = DATASET_CONFIG[dataset_name.lower()]
        local_path = os.path.join(base_path, dataset_name.lower())

        return cls(
            name=config["name"],
            num_classes=config["num_classes"],
            url=config["url"],
            description=config["description"],
            local_path=local_path,
            activity_mapping={},
        )

    @classmethod
    def custom_dataset(
        cls,
        name: str,
        path: str,
        activity_mapping: Dict[str, int],
    ) -> "DatasetConfig":
        """
        Create configuration for a custom dataset.

        Args:
            name: Dataset name
            path: Path to dataset directory
            activity_mapping: Mapping from activity names to indices

        Returns:
            DatasetConfig instance
        """
        return cls(
            name=name,
            num_classes=len(activity_mapping),
            url="",
            description="Custom dataset",
            local_path=path,
            activity_mapping=activity_mapping,
        )


@dataclass
class DatasetInfo:
    """
    Information about a loaded dataset.
    """
    name: str
    num_samples: int
    num_classes: int
    class_names: List[str]
    sequence_length: int
    feature_dim: Tuple[int, ...]
    split: str  # train, val, test
    file_paths: List[str] = field(default_factory=list)

