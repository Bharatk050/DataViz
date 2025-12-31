"""
Optimized Prediction Model Module
Trains models with tuned hyperparameters for better predictions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# Chart colors
COLORS = {
    'primary': '#0d9488',
    'secondary': '#f97316',
    'accent': '#8b5cf6',
    'success': '#10b981',
    'warning': '#f59e0b',
    'danger': '#ef4444',
    'bg_dark': '#0f172a',
    'bg_card': '#1e293b',
    'text': '#e2e8f0',
    'text_muted': '#94a3b8',
    'border': '#334155'
}


def preprocess_for_prediction(data: pd.DataFrame, target_column: str) -> tuple:
    """
    Preprocess data for ML prediction with advanced feature engineering.
    
    Returns:
        tuple: (X, y, feature_names, preprocessing_info)
    """
    df = data.copy()
    info = {'dropped_cols': [], 'encoded_cols': [], 'date_features': [], 'engineered_features': []}
    
    # Drop ID-like and name columns
    drop_patterns = ['id', 'name', 'ID', 'Name', 'INDEX', 'index']
    for col in df.columns:
        if any(pat.lower() in col.lower() for pat in drop_patterns) and col != target_column:
            if df[col].nunique() > len(df) * 0.5:  # High cardinality = likely ID
                df = df.drop(columns=[col])
                info['dropped_cols'].append(col)
    
    # Handle date columns - extract comprehensive features
    date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    for col in date_cols:
        df[f'{col}_year'] = df[col].dt.year
        df[f'{col}_month'] = df[col].dt.month
        df[f'{col}_day'] = df[col].dt.day
        df[f'{col}_dayofweek'] = df[col].dt.dayofweek
        df[f'{col}_quarter'] = df[col].dt.quarter
        df[f'{col}_is_weekend'] = (df[col].dt.dayofweek >= 5).astype(int)
        df[f'{col}_day_of_year'] = df[col].dt.dayofyear
        info['date_features'].extend([
            f'{col}_year', f'{col}_month', f'{col}_day', 
            f'{col}_dayofweek', f'{col}_quarter', f'{col}_is_weekend', f'{col}_day_of_year'
        ])
        df = df.drop(columns=[col])
    
    # Encode categorical columns with frequency encoding for high cardinality
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if target_column in cat_cols:
        cat_cols.remove(target_column)
    
    for col in cat_cols:
        if df[col].nunique() > 20:
            # Frequency encoding for high cardinality
            freq_map = df[col].value_counts(normalize=True).to_dict()
            df[col] = df[col].map(freq_map)
        else:
            # Label encoding for low cardinality
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        info['encoded_cols'].append(col)
    
    # Handle missing values with median for numeric
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # Fill any remaining with 0
    df = df.fillna(0)
    
    # Separate features and target
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in data")
    
    y = df[target_column]
    X = df.drop(columns=[target_column])
    
    # Remove any remaining non-numeric columns
    X = X.select_dtypes(include=[np.number])
    
    # Remove constant columns
    constant_cols = [col for col in X.columns if X[col].std() == 0]
    if constant_cols:
        X = X.drop(columns=constant_cols)
        info['dropped_cols'].extend(constant_cols)
    
    return X, y, X.columns.tolist(), info


def train_multiple_models(X, y, test_size=0.2, optimize=True):
    """
    Train multiple optimized models with tuned hyperparameters.
    
    Args:
        X: Features
        y: Target
        test_size: Test split ratio
        optimize: Whether to use hyperparameter optimization
    
    Returns:
        dict: Model results with predictions and metrics
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # Use RobustScaler for better handling of outliers
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Optimized model configurations
    n_features = X_train_scaled.shape[1]
    n_samples = X_train_scaled.shape[0]
    
    # Adaptive parameters based on dataset size
    n_estimators_rf = min(300, max(100, n_samples // 50))
    n_estimators_gb = min(200, max(50, n_samples // 100))
    max_depth_tree = min(20, max(5, int(np.log2(n_samples))))
    
    models = {
        'Ridge Regression': Ridge(
            alpha=1.0,
            solver='auto',
            max_iter=5000
        ),
        'ElasticNet': ElasticNet(
            alpha=0.5,
            l1_ratio=0.5,
            max_iter=5000,
            random_state=42
        ),
        'Decision Tree': DecisionTreeRegressor(
            max_depth=max_depth_tree,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42
        ),
        'Random Forest': RandomForestRegressor(
            n_estimators=n_estimators_rf,
            max_depth=max_depth_tree,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            n_jobs=-1,
            random_state=42,
            oob_score=True
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=n_estimators_gb,
            max_depth=min(8, max_depth_tree),
            learning_rate=0.1,
            subsample=0.8,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=10
        ),
        'Extra Trees': ExtraTreesRegressor(
            n_estimators=n_estimators_rf,
            max_depth=max_depth_tree,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            n_jobs=-1,
            random_state=42
        ),
        'AdaBoost': AdaBoostRegressor(
            n_estimators=min(100, n_estimators_gb),
            learning_rate=0.1,
            random_state=42
        )
    }
    
    # Add KNN if dataset is not too large
    if n_samples < 10000:
        k = min(15, max(3, int(np.sqrt(n_samples) / 2)))
        models['K-Neighbors'] = KNeighborsRegressor(
            n_neighbors=k,
            weights='distance',
            algorithm='auto',
            n_jobs=-1
        )
    
    results = {}
    
    for name, model in models.items():
        try:
            # Train
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            # Cross-validation with more folds for stability
            cv_folds = min(10, max(5, n_samples // 500))
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring='r2', n_jobs=-1)
            
            # Calculate metrics
            r2 = r2_score(y_test, y_pred_test)
            r2_train = r2_score(y_train, y_pred_train)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            mae = mean_absolute_error(y_test, y_pred_test)
            
            # Calculate MAPE (avoid division by zero)
            mask = y_test != 0
            if mask.sum() > 0:
                mape = np.mean(np.abs((y_test[mask] - y_pred_test[mask]) / y_test[mask])) * 100
            else:
                mape = np.nan
            
            # Calculate adjusted R²
            n = len(y_test)
            p = X_test_scaled.shape[1]
            adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2
            
            # Overfitting check
            overfit_ratio = r2_train / r2 if r2 > 0 else float('inf')
            
            # Feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importance = np.abs(model.coef_)
            else:
                importance = None
            
            results[name] = {
                'model': model,
                'scaler': scaler,
                'y_test': y_test,
                'y_pred': y_pred_test,
                'y_train': y_train,
                'y_pred_train': y_pred_train,
                'metrics': {
                    'r2': r2,
                    'r2_train': r2_train,
                    'adj_r2': adj_r2,
                    'rmse': rmse,
                    'mae': mae,
                    'mape': mape,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'overfit_ratio': overfit_ratio
                },
                'feature_importance': importance,
                'feature_names': X.columns.tolist(),
                'n_features': n_features,
                'n_samples': n_samples
            }
        except Exception as e:
            print(f"Error training {name}: {e}")
    
    return results


def get_best_model(results: dict) -> tuple:
    """Get the best model based on adjusted R² and stability."""
    if not results:
        return None, None
    
    # Score models based on multiple criteria
    scores = {}
    for name, res in results.items():
        m = res['metrics']
        # Weighted score: R² (40%), CV stability (30%), no overfitting (30%)
        stability_score = max(0, 1 - m['cv_std'] * 5)  # Lower std = higher score
        overfit_penalty = min(1, 1 / m['overfit_ratio']) if m['overfit_ratio'] > 1.1 else 1
        
        scores[name] = (
            m['r2'] * 0.4 + 
            m['cv_mean'] * 0.3 + 
            stability_score * 0.15 +
            overfit_penalty * 0.15
        )
    
    best_name = max(scores, key=scores.get)
    return best_name, results[best_name]


def get_reliability_rating(metrics: dict) -> tuple:
    """
    Rate model reliability based on multiple metrics.
    
    Returns:
        tuple: (rating, description, color)
    """
    r2 = metrics['r2']
    cv_std = metrics['cv_std']
    overfit_ratio = metrics.get('overfit_ratio', 1.0)
    
    # Check for overfitting
    if overfit_ratio > 1.5:
        return "Overfitting", "Model performs much better on training data - may not generalize well", COLORS['danger']
    
    # Rate based on R² and stability
    if r2 >= 0.9 and cv_std < 0.03:
        return "Excellent", "Highly reliable predictions with great stability", COLORS['success']
    elif r2 >= 0.85 and cv_std < 0.05:
        return "Very Good", "Very reliable for most predictions", '#22d3ee'
    elif r2 >= 0.75 and cv_std < 0.08:
        return "Good", "Reliable predictions with acceptable variance", COLORS['primary']
    elif r2 >= 0.6 and cv_std < 0.1:
        return "Moderate", "Decent predictions - use with some caution", COLORS['warning']
    elif r2 >= 0.4:
        return "Fair", "Limited predictive power - interpret carefully", '#fb923c'
    else:
        return "Low", "Model may not be reliable for predictions", COLORS['danger']


def plot_model_comparison(results: dict) -> plt.Figure:
    """Create an enhanced comparison chart of all models."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=COLORS['bg_dark'])
    
    models = list(results.keys())
    
    # 1. R² Scores (Test vs Train)
    ax1 = axes[0, 0]
    ax1.set_facecolor(COLORS['bg_card'])
    
    r2_test = [results[m]['metrics']['r2'] for m in models]
    r2_train = [results[m]['metrics']['r2_train'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax1.barh(x - width/2, r2_test, width, label='Test R²', color=COLORS['primary'], alpha=0.9)
    bars2 = ax1.barh(x + width/2, r2_train, width, label='Train R²', color=COLORS['secondary'], alpha=0.7)
    
    ax1.set_yticks(x)
    ax1.set_yticklabels([m[:12] for m in models], fontsize=9, color=COLORS['text'])
    ax1.set_xlabel('R² Score', color=COLORS['text'])
    ax1.set_title('R² Score: Test vs Train', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax1.axvline(x=0.7, color=COLORS['text_muted'], linestyle='--', alpha=0.5, label='Good threshold')
    ax1.set_xlim(0, 1.05)
    ax1.legend(frameon=False, labelcolor=COLORS['text'], fontsize=8)
    
    # 2. RMSE Comparison
    ax2 = axes[0, 1]
    ax2.set_facecolor(COLORS['bg_card'])
    rmse_scores = [results[m]['metrics']['rmse'] for m in models]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(models)))
    bars = ax2.barh(range(len(models)), rmse_scores, color=colors, height=0.6)
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels([m[:12] for m in models], fontsize=9, color=COLORS['text'])
    ax2.set_xlabel('RMSE', color=COLORS['text'])
    ax2.set_title('RMSE (Lower = Better)', fontsize=11, fontweight='bold', color=COLORS['text'])
    
    # Add value labels
    for bar, val in zip(bars, rmse_scores):
        ax2.text(val + max(rmse_scores) * 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=8, color=COLORS['text'])
    
    # 3. Cross-Validation Stability
    ax3 = axes[1, 0]
    ax3.set_facecolor(COLORS['bg_card'])
    cv_means = [results[m]['metrics']['cv_mean'] for m in models]
    cv_stds = [results[m]['metrics']['cv_std'] for m in models]
    colors = [COLORS['success'] if std < 0.05 else COLORS['warning'] if std < 0.1 else COLORS['danger'] for std in cv_stds]
    
    bars = ax3.barh(range(len(models)), cv_means, xerr=cv_stds, color=colors, height=0.6, capsize=4, ecolor=COLORS['text_muted'])
    ax3.set_yticks(range(len(models)))
    ax3.set_yticklabels([m[:12] for m in models], fontsize=9, color=COLORS['text'])
    ax3.set_xlabel('CV R² Score', color=COLORS['text'])
    ax3.set_title('Cross-Validation Stability', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax3.set_xlim(0, 1.05)
    
    # 4. MAE Comparison
    ax4 = axes[1, 1]
    ax4.set_facecolor(COLORS['bg_card'])
    mae_scores = [results[m]['metrics']['mae'] for m in models]
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(models)))
    bars = ax4.barh(range(len(models)), mae_scores, color=colors, height=0.6)
    ax4.set_yticks(range(len(models)))
    ax4.set_yticklabels([m[:12] for m in models], fontsize=9, color=COLORS['text'])
    ax4.set_xlabel('MAE', color=COLORS['text'])
    ax4.set_title('MAE (Lower = Better)', fontsize=11, fontweight='bold', color=COLORS['text'])
    
    for ax in axes.flat:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(COLORS['border'])
        ax.spines['bottom'].set_color(COLORS['border'])
        ax.tick_params(colors=COLORS['text_muted'])
        ax.grid(True, alpha=0.2, color=COLORS['border'], axis='x')
    
    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(y_test, y_pred, model_name: str, metrics: dict) -> plt.Figure:
    """Create enhanced actual vs predicted scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_card'])
    
    # Scatter plot with density coloring
    ax.scatter(y_test, y_pred, alpha=0.5, color=COLORS['primary'], s=30, edgecolor='white', linewidth=0.3)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], '--', color=COLORS['danger'], linewidth=2, label='Perfect Prediction')
    
    # Regression trend line
    z = np.polyfit(y_test, y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    ax.plot(x_line, p(x_line), '-', color=COLORS['secondary'], linewidth=2, label=f'Trend (slope={z[0]:.2f})')
    
    ax.set_xlabel('Actual Values', color=COLORS['text'], fontsize=11)
    ax.set_ylabel('Predicted Values', color=COLORS['text'], fontsize=11)
    ax.set_title(f'Actual vs Predicted - {model_name}', fontsize=13, fontweight='bold', color=COLORS['text'])
    ax.legend(frameon=False, labelcolor=COLORS['text'])
    
    # Enhanced metrics box
    adj_r2 = metrics.get('adj_r2', metrics['r2'])
    metrics_text = f"R² = {metrics['r2']:.4f}\nAdj R² = {adj_r2:.4f}\nRMSE = {metrics['rmse']:.2f}\nMAE = {metrics['mae']:.2f}"
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', color=COLORS['text'],
            bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['bg_card'], edgecolor=COLORS['border'], alpha=0.9))
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['border'])
    ax.spines['bottom'].set_color(COLORS['border'])
    ax.tick_params(colors=COLORS['text_muted'])
    ax.grid(True, alpha=0.2, color=COLORS['border'])
    
    plt.tight_layout()
    return fig


def plot_residuals(y_test, y_pred, model_name: str) -> plt.Figure:
    """Create enhanced residual analysis plots."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=COLORS['bg_dark'])
    
    residuals = y_test.values - y_pred if hasattr(y_test, 'values') else y_test - y_pred
    
    # 1. Residual distribution
    ax1 = axes[0]
    ax1.set_facecolor(COLORS['bg_card'])
    n, bins, patches = ax1.hist(residuals, bins=40, color=COLORS['primary'], edgecolor=COLORS['bg_card'], alpha=0.8, density=True)
    
    # Add normal distribution overlay
    from scipy import stats
    mu, std = stats.norm.fit(residuals)
    x = np.linspace(residuals.min(), residuals.max(), 100)
    ax1.plot(x, stats.norm.pdf(x, mu, std), color=COLORS['secondary'], linewidth=2, label=f'Normal fit (μ={mu:.2f})')
    
    ax1.axvline(0, color=COLORS['danger'], linestyle='--', linewidth=2, label='Zero')
    ax1.set_xlabel('Residual', color=COLORS['text'])
    ax1.set_ylabel('Density', color=COLORS['text'])
    ax1.set_title('Residual Distribution', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax1.legend(frameon=False, labelcolor=COLORS['text'], fontsize=8)
    
    # 2. Residuals vs Predicted
    ax2 = axes[1]
    ax2.set_facecolor(COLORS['bg_card'])
    ax2.scatter(y_pred, residuals, alpha=0.5, color=COLORS['accent'], s=20, edgecolor='white', linewidth=0.3)
    ax2.axhline(0, color=COLORS['danger'], linestyle='--', linewidth=2)
    
    # Add trend line to check for patterns
    z = np.polyfit(y_pred, residuals, 1)
    p = np.poly1d(z)
    ax2.plot(sorted(y_pred), p(sorted(y_pred)), color=COLORS['warning'], linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Predicted Values', color=COLORS['text'])
    ax2.set_ylabel('Residuals', color=COLORS['text'])
    ax2.set_title('Residuals vs Predicted', fontsize=11, fontweight='bold', color=COLORS['text'])
    
    # 3. Q-Q Plot
    ax3 = axes[2]
    ax3.set_facecolor(COLORS['bg_card'])
    stats.probplot(residuals, dist="norm", plot=ax3)
    ax3.get_lines()[0].set_markerfacecolor(COLORS['primary'])
    ax3.get_lines()[0].set_markeredgecolor('white')
    ax3.get_lines()[0].set_markersize(5)
    ax3.get_lines()[1].set_color(COLORS['danger'])
    ax3.set_title('Q-Q Plot (Normality Check)', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax3.set_xlabel('Theoretical Quantiles', color=COLORS['text'])
    ax3.set_ylabel('Sample Quantiles', color=COLORS['text'])
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(COLORS['border'])
        ax.spines['bottom'].set_color(COLORS['border'])
        ax.tick_params(colors=COLORS['text_muted'])
        ax.grid(True, alpha=0.2, color=COLORS['border'])
    
    plt.suptitle(f'Residual Analysis - {model_name}', fontsize=13, fontweight='bold', color=COLORS['text'], y=1.02)
    plt.tight_layout()
    return fig


def plot_feature_importance(importance, feature_names, model_name: str) -> plt.Figure:
    """Create enhanced feature importance chart."""
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_card'])
    
    # Sort by importance and take top 15
    indices = np.argsort(importance)[-15:]
    top_importance = importance[indices]
    top_features = [feature_names[i] for i in indices]
    
    # Normalize for color mapping
    norm_importance = (top_importance - top_importance.min()) / (top_importance.max() - top_importance.min() + 1e-10)
    colors = plt.cm.viridis(0.3 + 0.6 * norm_importance)
    
    bars = ax.barh(range(len(indices)), top_importance, color=colors, height=0.7, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([f[:25] for f in top_features], fontsize=9, color=COLORS['text'])
    ax.set_xlabel('Importance Score', color=COLORS['text'])
    ax.set_title(f'Top 15 Feature Importance - {model_name}', fontsize=13, fontweight='bold', color=COLORS['text'])
    
    # Add percentage labels
    total_importance = importance.sum()
    for bar, val in zip(bars, top_importance):
        pct = (val / total_importance) * 100
        ax.text(val + top_importance.max() * 0.02, bar.get_y() + bar.get_height()/2,
               f'{pct:.1f}%', va='center', fontsize=8, color=COLORS['text'])
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['border'])
    ax.spines['bottom'].set_color(COLORS['border'])
    ax.tick_params(colors=COLORS['text_muted'])
    ax.grid(True, alpha=0.2, color=COLORS['border'], axis='x')
    
    plt.tight_layout()
    return fig


def plot_prediction_trend(y_test, y_pred, model_name: str) -> plt.Figure:
    """Plot prediction trend comparison."""
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=COLORS['bg_dark'])
    ax.set_facecolor(COLORS['bg_card'])
    
    # Get values
    y_test_vals = y_test.values if hasattr(y_test, 'values') else y_test
    
    # Sort by actual values for better visualization
    sorted_idx = np.argsort(y_test_vals)
    y_test_sorted = y_test_vals[sorted_idx]
    y_pred_sorted = y_pred[sorted_idx]
    
    # Limit samples for clarity
    max_points = 100
    if len(y_test_sorted) > max_points:
        step = len(y_test_sorted) // max_points
        y_test_sorted = y_test_sorted[::step]
        y_pred_sorted = y_pred_sorted[::step]
    
    x = range(len(y_test_sorted))
    
    # Plot with enhanced styling
    ax.plot(x, y_test_sorted, 'o-', color=COLORS['primary'], linewidth=2, markersize=4, label='Actual', alpha=0.9)
    ax.plot(x, y_pred_sorted, 's-', color=COLORS['secondary'], linewidth=2, markersize=4, label='Predicted', alpha=0.9)
    
    # Fill between to show difference
    ax.fill_between(x, y_test_sorted, y_pred_sorted, alpha=0.2, color=COLORS['accent'], label='Difference')
    
    ax.set_xlabel('Sample (sorted by actual value)', color=COLORS['text'])
    ax.set_ylabel('Value', color=COLORS['text'])
    ax.set_title(f'Prediction Trend Comparison - {model_name}', fontsize=13, fontweight='bold', color=COLORS['text'])
    ax.legend(frameon=False, labelcolor=COLORS['text'])
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS['border'])
    ax.spines['bottom'].set_color(COLORS['border'])
    ax.tick_params(colors=COLORS['text_muted'])
    ax.grid(True, alpha=0.2, color=COLORS['border'])
    
    plt.tight_layout()
    return fig
