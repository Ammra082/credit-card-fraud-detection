"""
Model Training Module
=====================
Train and compare multiple classifiers for fraud detection,
with proper handling of class imbalance.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

logger = logging.getLogger(__name__)


def get_models() -> Dict[str, Any]:
    """
    Define the model configurations to train.
    
    Returns:
        Dictionary of model name -> model instance
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42,
            solver='lbfgs',
            n_jobs=-1
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            max_depth=10,
            min_samples_split=5,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=None,  # Will be set dynamically
            random_state=42,
            eval_metric='aucpr',
            use_label_encoder=False,
            n_jobs=-1
        ),
    }
    
    return models


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE oversampling to handle class imbalance.
    
    Args:
        X_train: Training features
        y_train: Training labels
        sampling_strategy: Ratio of minority to majority class after resampling
        random_state: Random seed
    
    Returns:
        Resampled (X_train, y_train)
    """
    logger.info(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    
    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=random_state,
    )
    
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    logger.info(f"After SMOTE:  { pd.Series(y_resampled).value_counts().to_dict()}")
    
    return X_resampled, y_resampled


def train_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str = 'Model'
) -> Any:
    """
    Train a single model.
    
    Args:
        model: Scikit-learn compatible model
        X_train: Training features
        y_train: Training labels
        model_name: Name for logging
    
    Returns:
        Trained model
    """
    logger.info(f"Training {model_name}...")
    
    # Set scale_pos_weight for XGBoost
    if isinstance(model, XGBClassifier):
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        model.set_params(scale_pos_weight=neg_count / pos_count)
        logger.info(f"  XGBoost scale_pos_weight: {neg_count / pos_count:.2f}")
    
    model.fit(X_train, y_train)
    logger.info(f"  {model_name} training complete.")
    
    return model


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str = 'Model',
    cv_folds: int = 5,
    scoring: str = 'roc_auc'
) -> dict:
    """
    Perform stratified k-fold cross-validation.
    
    Args:
        model: Scikit-learn compatible model
        X: Feature matrix
        y: Target vector
        model_name: Name for logging
        cv_folds: Number of CV folds
        scoring: Scoring metric
    
    Returns:
        Dictionary with CV results
    """
    logger.info(f"Cross-validating {model_name} ({cv_folds}-fold, metric={scoring})...")
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )
    
    results = {
        'model_name': model_name,
        'mean_score': round(scores.mean(), 4),
        'std_score': round(scores.std(), 4),
        'all_scores': scores.tolist(),
    }
    
    logger.info(
        f"  {model_name} CV {scoring}: "
        f"{results['mean_score']:.4f} (+/- {results['std_score']:.4f})"
    )
    
    return results


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    use_smote: bool = True
) -> Dict[str, Any]:
    """
    Train all models and return trained instances.
    
    Args:
        X_train: Training features
        y_train: Training labels
        use_smote: Whether to apply SMOTE before training
    
    Returns:
        Dictionary of model name -> trained model
    """
    if use_smote:
        X_train_processed, y_train_processed = apply_smote(X_train, y_train)
    else:
        X_train_processed, y_train_processed = X_train, y_train
    
    models = get_models()
    trained_models = {}
    
    for name, model in models.items():
        trained_model = train_model(
            model, X_train_processed, y_train_processed, model_name=name
        )
        trained_models[name] = trained_model
    
    return trained_models
