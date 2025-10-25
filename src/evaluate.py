"""
SafeTrack Model Evaluation
Comprehensive evaluation and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, f1_score, precision_score, recall_score
)
import joblib


def load_test_results(test_predictions_path="output/test_predictions.csv"):
    """Load test predictions"""
    df = pd.read_csv(test_predictions_path)
    return df


def plot_confusion_matrix(y_true, y_pred, output_path="output/confusion_matrix.png"):
    """Plot confusion matrix heatmap"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=['Low', 'Medium', 'High'],
        yticklabels=['Low', 'Medium', 'High']
    )
    plt.title('Confusion Matrix - Women Safety Risk Prediction', fontsize=14, fontweight='bold')
    plt.ylabel('Actual Risk Level')
    plt.xlabel('Predicted Risk Level')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {output_path}")
    plt.close()


def plot_feature_importance(importance_path="output/feature_importance.csv", 
                            output_path="output/feature_importance.png",
                            top_n=15):
    """Plot feature importance"""
    df = pd.read_csv(importance_path).head(top_n)
    
    plt.figure(figsize=(10, 8))
    plt.barh(df['feature'], df['importance'], color='steelblue')
    plt.xlabel('Importance (Gain)', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance plot saved to {output_path}")
    plt.close()


def plot_risk_distribution(y_true, y_pred, output_path="output/risk_distribution.png"):
    """Plot actual vs predicted risk distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Actual distribution
    labels = ['Low', 'Medium', 'High']
    actual_counts = pd.Series(y_true).value_counts().sort_index()
    axes[0].bar(labels, actual_counts.values, color='skyblue', edgecolor='black')
    axes[0].set_title('Actual Risk Distribution', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count')
    axes[0].set_xlabel('Risk Level')
    
    # Predicted distribution
    pred_counts = pd.Series(y_pred).value_counts().sort_index()
    axes[1].bar(labels, pred_counts.values, color='salmon', edgecolor='black')
    axes[1].set_title('Predicted Risk Distribution', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Count')
    axes[1].set_xlabel('Risk Level')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Risk distribution plot saved to {output_path}")
    plt.close()


def calculate_metrics(y_true, y_pred):
    """Calculate and display all metrics"""
    print("\n" + "="*60)
    print("MODEL PERFORMANCE METRICS")
    print("="*60)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    print("\nPer-Class Metrics:")
    print(classification_report(
        y_true, 
        y_pred,
        target_names=['Low', 'Medium', 'High'],
        digits=4
    ))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def save_evaluation_report(metrics, output_path="output/evaluation_report.txt"):
    """Save evaluation report to text file"""
    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("SAFETRACK - WOMEN SAFETY RISK PREDICTION MODEL\n")
        f.write("Evaluation Report\n")
        f.write("="*60 + "\n\n")
        
        f.write("Overall Performance:\n")
        f.write(f"  Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics['precision']:.4f}\n")
        f.write(f"  Recall:    {metrics['recall']:.4f}\n")
        f.write(f"  F1-Score:  {metrics['f1_score']:.4f}\n\n")
        
        f.write("Model Type: LightGBM Gradient Boosting\n")
        f.write("Task: Multi-class Classification (Low/Medium/High Risk)\n")
        f.write("Dataset: India Crime Dataset (Female Victims)\n")
        f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"\n✓ Evaluation report saved to {output_path}")


def main():
    """Main evaluation pipeline"""
    print("="*60)
    print("SAFETRACK MODEL EVALUATION")
    print("="*60)
    
    # Load test results
    print("\nLoading test predictions...")
    results = load_test_results()
    y_true = results['actual'].values
    y_pred = results['predicted'].values
    
    print(f"✓ Loaded {len(results):,} test predictions")
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrix(y_true, y_pred)
    plot_feature_importance()
    plot_risk_distribution(y_true, y_pred)
    
    # Save report
    save_evaluation_report(metrics)
    
    print("\n" + "="*60)
    print("✅ EVALUATION COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - output/confusion_matrix.png")
    print("  - output/feature_importance.png")
    print("  - output/risk_distribution.png")
    print("  - output/evaluation_report.txt")


if __name__ == "__main__":
    main()
