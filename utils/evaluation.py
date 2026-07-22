"""
Evaluation metrics for Human Activity Recognition models.
Provides accuracy, precision, recall, F1-score, and confusion matrix computation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import ACTIVITY_CLASSES, IDX_TO_ACTIVITY


class Evaluator:
    """
    Evaluate and visualize model performance for activity recognition.
    """

    def __init__(self, class_names: List[str] = None):
        self.class_names = class_names or ACTIVITY_CLASSES
        self.num_classes = len(self.class_names)

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics.

        Args:
            y_true: Ground truth labels (integer encoded)
            y_pred: Predicted labels (integer encoded)
            y_prob: Predicted probabilities (optional)

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        # Overall accuracy
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

        # Per-class metrics (weighted average)
        metrics["precision"] = float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        metrics["f1_score"] = float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        # Macro average (treats all classes equally)
        metrics["precision_macro"] = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        metrics["recall_macro"] = float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        )
        metrics["f1_macro"] = float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        )

        # AUC-ROC if probabilities are provided
        if y_prob is not None and len(np.unique(y_true)) > 1:
            try:
                # Convert to one-hot for multi-class AUC
                y_true_onehot = np.eye(self.num_classes)[y_true]
                metrics["auc_roc"] = float(
                    roc_auc_score(
                        y_true_onehot,
                        y_prob,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
            except Exception:
                metrics["auc_roc"] = 0.0

        return metrics

    def compute_per_class_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> pd.DataFrame:
        """
        Compute per-class precision, recall, F1-score.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            DataFrame with per-class metrics
        """
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names[
                : len(np.unique(np.concatenate([y_true, y_pred])))
            ],
            output_dict=True,
            zero_division=0,
        )

        # Convert to DataFrame
        df = pd.DataFrame(report).T
        df = df.drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")

        df = df.reset_index().rename(columns={"index": "class"})
        df["class"] = df["class"].apply(
            lambda x: self.class_names[int(x)] if x.isdigit() else x
        )

        return df

    def compute_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> np.ndarray:
        """
        Compute confusion matrix.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Confusion matrix as numpy array
        """
        return confusion_matrix(y_true, y_pred)

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        normalize: bool = True,
    ) -> go.Figure:
        """
        Create confusion matrix heatmap using Plotly.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            normalize: Whether to normalize values

        Returns:
            Plotly figure object
        """
        cm = self.compute_confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
            cm = np.round(cm, 3)

        # Get unique classes present in data
        unique_classes = sorted(
            set(np.unique(y_true)).union(set(np.unique(y_pred)))
        )
        labels = [
            self.class_names[i] if i < len(self.class_names) else f"Class {i}"
            for i in unique_classes
        ]

        fig = px.imshow(
            cm,
            x=labels,
            y=labels,
            color_continuous_scale="Blues",
            text_auto=".2f" if normalize else True,
            aspect="auto",
            title="Normalized Confusion Matrix" if normalize else "Confusion Matrix",
            labels=dict(x="Predicted", y="True", color="Value"),
        )

        fig.update_layout(
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            xaxis={"side": "bottom"},
            width=max(500, len(unique_classes) * 60),
            height=max(500, len(unique_classes) * 60),
        )

        return fig

    def plot_metrics_comparison(
        self,
        model_metrics: Dict[str, Dict[str, float]],
    ) -> go.Figure:
        """
        Create bar chart comparing metrics across models.

        Args:
            model_metrics: Dictionary mapping model names to metric dicts

        Returns:
            Plotly figure
        """
        metrics_of_interest = ["accuracy", "precision", "recall", "f1_score"]

        fig = go.Figure()

        for model_name, metrics in model_metrics.items():
            values = [metrics.get(m, 0) for m in metrics_of_interest]
            fig.add_trace(
                go.Bar(
                    name=model_name,
                    x=metrics_of_interest,
                    y=values,
                    text=[f"{v:.3f}" for v in values],
                    textposition="auto",
                )
            )

        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Metric",
            yaxis_title="Score",
            yaxis_range=[0, 1],
            barmode="group",
            height=500,
            width=800,
        )

        return fig

    def plot_class_distribution(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> go.Figure:
        """
        Plot class distribution comparison between true and predicted labels.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Plotly figure
        """
        fig = make_subplots(rows=1, cols=2, subplot_titles=("True Labels", "Predicted Labels"))

        true_counts = pd.Series(y_true).value_counts().sort_index()
        pred_counts = pd.Series(y_pred).value_counts().sort_index()

        true_labels = [
            self.class_names[i] if i < len(self.class_names) else f"Class {i}"
            for i in true_counts.index
        ]
        pred_labels = [
            self.class_names[i] if i < len(self.class_names) else f"Class {i}"
            for i in pred_counts.index
        ]

        fig.add_trace(
            go.Bar(x=true_labels, y=true_counts.values, marker_color="blue"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(x=pred_labels, y=pred_counts.values, marker_color="red"),
            row=1,
            col=2,
        )

        fig.update_layout(
            title="Class Distribution: True vs Predicted",
            height=400,
            width=1000,
            showlegend=False,
        )

        return fig

    def plot_confidence_distribution(
        self,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> go.Figure:
        """
        Plot distribution of prediction confidence scores.

        Args:
            y_pred: Predicted labels
            y_prob: Predicted probabilities (num_samples, num_classes)

        Returns:
            Plotly figure
        """
        # Get confidence for predicted class
        confidences = np.max(y_prob, axis=1)

        # Separate correct and incorrect predictions
        correct_conf = confidences[y_pred == y_pred]  # Placeholder logic
        # Actually compare with something meaningful

        fig = go.Figure()

        # Correct predictions (we need true labels for proper comparison)
        fig.add_trace(
            go.Histogram(
                x=confidences,
                nbinsx=20,
                name="All Predictions",
                marker_color="blue",
                opacity=0.7,
            )
        )

        fig.update_layout(
            title="Distribution of Prediction Confidence",
            xaxis_title="Confidence Score",
            yaxis_title="Count",
            height=400,
            width=600,
            bargap=0.1,
        )

        return fig

    def generate_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        model_name: str = "Model",
    ) -> str:
        """
        Generate a text report of evaluation results.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)
            model_name: Name of the model

        Returns:
            Formatted string report
        """
        metrics = self.compute_metrics(y_true, y_pred, y_prob)
        per_class = self.compute_per_class_metrics(y_true, y_pred)

        report_lines = [
            "=" * 60,
            f"  Evaluation Report: {model_name}",
            "=" * 60,
            "",
            "Overall Metrics:",
            f"  Accuracy : {metrics['accuracy']:.4f}",
            f"  Precision: {metrics['precision']:.4f}",
            f"  Recall   : {metrics['recall']:.4f}",
            f"  F1-Score : {metrics['f1_score']:.4f}",
            "",
            "Per-Class Metrics:",
            per_class.to_string(index=False),
            "",
            "=" * 60,
        ]

        return "\n".join(report_lines)

    @staticmethod
    def format_confidence_bar(
        confidence: float, width: int = 20
    ) -> str:
        """
        Create a text-based confidence bar.

        Args:
            confidence: Confidence value between 0 and 1
            width: Width of the bar in characters

        Returns:
            Formatted bar string
        """
        filled = int(confidence * width)
        bar = "█" * filled + "░" * (width - filled)
        return f"[{bar}] {confidence:.1%}"

