"""
Model Evaluation Module
=======================
Comprehensive evaluation metrics, plots, and comparison
tables for fraud detection models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, Any, List

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

# Output directory for figures
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports', 'figures')
os.makedirs(REPORTS_DIR, exist_ok=True)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = 'Model'
) -> dict:
    """
    Compute all evaluation metrics for a trained model.
    
    Args:
        model: Trained model with predict and predict_proba methods
        X_test: Test features
        y_test: True test labels
        model_name: Name for logging
    
    Returns:
        Dictionary with all metrics
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'model_name': model_name,
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        'avg_precision': round(average_precision_score(y_test, y_prob), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1': round(f1_score(y_test, y_pred), 4),
    }
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Evaluation Results: {model_name}")
    logger.info(f"{'='*50}")
    logger.info(f"  ROC-AUC:           {metrics['roc_auc']}")
    logger.info(f"  Avg Precision (PR):{metrics['avg_precision']}")
    logger.info(f"  Precision:         {metrics['precision']}")
    logger.info(f"  Recall:            {metrics['recall']}")
    logger.info(f"  F1-Score:          {metrics['f1']}")
    
    # Full classification report
    report = classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud'])
    logger.info(f"\n{report}")
    
    return metrics


def plot_confusion_matrix(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = 'Model',
    save: bool = True
) -> plt.Figure:
    """
    Plot a styled confusion matrix.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Legitimate', 'Fraud'],
        yticklabels=['Legitimate', 'Fraud'],
        ax=ax
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14)
    plt.tight_layout()
    
    if save:
        filepath = os.path.join(REPORTS_DIR, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {filepath}")
    
    return fig


def plot_roc_curves(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True
) -> plt.Figure:
    """
    Plot ROC curves for all models on one figure.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    
    for (name, model), color in zip(models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC = {auc:.4f})')
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Baseline')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve Comparison', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        filepath = os.path.join(REPORTS_DIR, 'roc_curves.png')
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Saved ROC curves to {filepath}")
    
    return fig


def plot_precision_recall_curves(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True
) -> plt.Figure:
    """
    Plot Precision-Recall curves for all models.
    This is more informative than ROC for imbalanced datasets.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    
    for (name, model), color in zip(models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, color=color, linewidth=2, label=f'{name} (AP = {ap:.4f})')
    
    # Baseline: ratio of positive class
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='k', linestyle='--', linewidth=1, label=f'Baseline ({baseline:.4f})')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve Comparison', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        filepath = os.path.join(REPORTS_DIR, 'precision_recall_curves.png')
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Saved PR curves to {filepath}")
    
    return fig


def compare_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> pd.DataFrame:
    """
    Create a comparison table of all models.
    
    Returns:
        DataFrame with metrics for each model
    """
    results = []
    
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, model_name=name)
        results.append(metrics)
    
    comparison_df = pd.DataFrame(results).set_index('model_name')
    comparison_df = comparison_df.sort_values('f1', ascending=False)
    
    logger.info(f"\nModel Comparison:\n{comparison_df.to_string()}")
    
    return comparison_df


def plot_feature_importance(
    model,
    feature_names: list,
    model_name: str = 'Model',
    top_n: int = 20,
    save: bool = True
) -> plt.Figure:
    """
    Plot feature importance for tree-based models.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        logger.warning(f"{model_name} does not have feature_importances_ attribute")
        return None
    
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top_features)), top_importances[::-1], color='#2196F3')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1], fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances - {model_name}', fontsize=14)
    plt.tight_layout()
    
    if save:
        filepath = os.path.join(REPORTS_DIR, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"Saved feature importance to {filepath}")
    
    return fig
