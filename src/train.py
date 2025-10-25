"""
SafeTrack Model Training
Train classification model for women safety risk prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import lightgbm as lgb
import joblib
from datetime import datetime


class SafetyRiskModel:
    """LightGBM classifier for safety risk prediction"""
    
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.label_map = {'Low': 0, 'Medium': 1, 'High': 2}
        self.reverse_label_map = {0: 'Low', 1: 'Medium', 2: 'High'}
        
    def prepare_data(self, df, feature_columns, target_column='risk_level'):
        """Prepare features and target"""
        print("\nPreparing data for training...")
        
        # Get features
        X = df[feature_columns].copy()
        
        # Encode target
        y = df[target_column].map(self.label_map)
        
        # Convert categorical dtype to integer (LightGBM compatibility)
        if y.dtype.name == 'category':
            y = y.astype(int)
        
        # Handle any missing values
        X = X.fillna(0)
        
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Target distribution:")
        print(y.value_counts().sort_index())
        
        return X, y
    
    def train(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model"""
        print("\n" + "="*60)
        print("TRAINING MODEL")
        print("="*60)
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # LightGBM parameters
        params = {
            'objective': 'multiclass',
            'num_class': 3,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train
        print("\nTraining LightGBM classifier...")
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=50)
            ]
        )
        
        print(f"\n✓ Training complete (best iteration: {self.model.best_iteration})")
        return self
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_class = np.argmax(y_pred, axis=1)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred_class)
        print(f"\n✓ Accuracy: {accuracy:.4f}")
        
        print("\n--- Classification Report ---")
        print(classification_report(
            y_test, 
            y_pred_class,
            target_names=['Low', 'Medium', 'High'],
            digits=4
        ))
        
        print("\n--- Confusion Matrix ---")
        cm = confusion_matrix(y_test, y_pred_class)
        print("           Predicted")
        print("           Low  Med  High")
        for i, label in enumerate(['Low', 'Medium', 'High']):
            print(f"Actual {label:6s} {cm[i]}")
        
        return {
            'accuracy': accuracy,
            'y_pred': y_pred_class,
            'y_pred_proba': y_pred
        }
    
    def get_feature_importance(self, top_n=15):
        """Get feature importance"""
        importance = self.model.feature_importance(importance_type='gain')
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("\n" + "="*60)
        print(f"TOP {top_n} IMPORTANT FEATURES")
        print("="*60)
        print(feature_importance.head(top_n).to_string(index=False))
        
        return feature_importance
    
    def predict(self, X):
        """Predict risk levels"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        y_pred_proba = self.model.predict(X)
        y_pred_class = np.argmax(y_pred_proba, axis=1)
        
        return y_pred_class, y_pred_proba
    
    def predict_risk_level(self, X):
        """Predict risk level as string (Low/Medium/High)"""
        y_pred_class, y_pred_proba = self.predict(X)
        risk_levels = [self.reverse_label_map[c] for c in y_pred_class]
        return risk_levels, y_pred_proba
    
    def save(self, model_path):
        """Save trained model"""
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map
        }, model_path)
        
        print(f"\n✓ Model saved to {model_path}")
    
    def load(self, model_path):
        """Load trained model"""
        data = joblib.load(model_path)
        self.model = data['model']
        self.feature_names = data['feature_names']
        self.label_map = data['label_map']
        self.reverse_label_map = data['reverse_label_map']
        print(f"✓ Model loaded from {model_path}")
        return self


def main():
    """Main training pipeline"""
    # Load feature-engineered data
    print("Loading feature data...")
    df = pd.read_csv("data/features.csv")
    print(f"✓ Loaded {len(df):,} records with {len(df.columns)} columns")
    
    # Feature columns (from pipeline.py)
    feature_columns = [
        'hour', 'day_of_week', 'month', 'is_weekend', 'is_late_night',
        'victim_age', 'weapon_risk_score', 'police_deployed',
        'is_high_risk_crime', 'is_violent', 'case_closed_binary',
        'city_crime_count', 'city_high_risk_rate',
        'city_time_crime_count', 'city_hour_crime_count',
        'city_encoded', 'crime_type_encoded', 'weapon_encoded',
        'crime_domain_encoded', 'time_of_day_encoded'
    ]
    
    # Initialize model
    model = SafetyRiskModel()
    
    # Prepare data
    X, y = model.prepare_data(df, feature_columns)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Further split train into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    
    print(f"\n✓ Data split:")
    print(f"  Train: {len(X_train):,} samples")
    print(f"  Validation: {len(X_val):,} samples")
    print(f"  Test: {len(X_test):,} samples")
    
    # Train model
    model.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    results = model.evaluate(X_test, y_test)
    
    # Feature importance
    importance_df = model.get_feature_importance()
    
    # Save model
    model.save("models/safety_risk_model.pkl")
    
    # Save test results
    output_path = Path("output")
    output_path.mkdir(parents=True, exist_ok=True)
    
    importance_df.to_csv(output_path / "feature_importance.csv", index=False)
    print(f"\n✓ Feature importance saved to {output_path / 'feature_importance.csv'}")
    
    # Save test predictions
    test_results = pd.DataFrame({
        'actual': y_test,
        'predicted': results['y_pred'],
        'prob_low': results['y_pred_proba'][:, 0],
        'prob_medium': results['y_pred_proba'][:, 1],
        'prob_high': results['y_pred_proba'][:, 2]
    })
    test_results.to_csv(output_path / "test_predictions.csv", index=False)
    print(f"✓ Test predictions saved to {output_path / 'test_predictions.csv'}")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"Model saved: models/safety_risk_model.pkl")
    print(f"Test Accuracy: {results['accuracy']:.4f}")


if __name__ == "__main__":
    main()
