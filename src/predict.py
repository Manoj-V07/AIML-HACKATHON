"""
SafeTrack Prediction Module
Make predictions on new data for women safety risk assessment
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime


class SafetyRiskPredictor:
    """Predict safety risk for given location and time"""
    
    def __init__(self, model_path="models/safety_risk_model.pkl", 
                 feature_engineer_path="models/feature_engineer.pkl"):
        """Load trained model and feature engineer"""
        print("Loading SafeTrack prediction model...")
        
        # Add src to path for unpickling
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        
        # Load model
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.reverse_label_map = model_data['reverse_label_map']
        
        # Load feature engineer
        self.feature_engineer = joblib.load(feature_engineer_path)
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Feature engineer loaded from {feature_engineer_path}")
    
    def predict_risk(self, city, date_time, crime_type="ASSAULT", 
                    victim_age=25, weapon="None", is_violent=True):
        """
        Predict safety risk level for a given scenario
        
        Parameters:
        -----------
        city : str
            City name (e.g., 'Mumbai', 'Delhi', 'Bangalore')
        date_time : str or datetime
            Date and time in format 'YYYY-MM-DD HH:MM' or datetime object
        crime_type : str (optional)
            Expected crime type (default: 'ASSAULT')
        victim_age : int (optional)
            Age of potential victim (default: 25)
        weapon : str (optional)
            Weapon type (default: 'None')
        is_violent : bool (optional)
            Whether it's a violent crime context (default: True)
        
        Returns:
        --------
        dict : Prediction results with risk level and probabilities
        """
        
        # Parse datetime
        if isinstance(date_time, str):
            dt = pd.to_datetime(date_time)
        else:
            dt = date_time
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'city': city,
            'date_occurred': dt,
            'time_occurred': dt,
            'hour': dt.hour,
            'day_of_week': dt.dayofweek,
            'month': dt.month,
            'year': dt.year,
            'crime_type': crime_type,
            'victim_age': victim_age,
            'weapon': weapon,
            'crime_domain': 'Violent Crime' if is_violent else 'Other Crime',
            'police_deployed': 10,  # Default assumption
            'case_closed_binary': 0  # Assume ongoing/unsolved for risk assessment
        }])
        
        # Engineer features (using loaded feature engineer)
        # Note: We need to handle this carefully as some features depend on dataset aggregations
        try:
            input_data = self.feature_engineer.create_temporal_features(input_data)
            input_data = self.feature_engineer.create_crime_features(input_data)
            
            # For location features, use default values if city not in training data
            input_data['city_crime_count'] = 1000  # Default
            input_data['city_high_risk_rate'] = 0.3  # Default
            input_data['city_time_crime_count'] = 100  # Default
            input_data['city_hour_crime_count'] = 50  # Default
            
            # Encode categorical features
            for col in ['city', 'crime_type', 'weapon', 'crime_domain', 'time_of_day']:
                try:
                    input_data[f'{col}_encoded'] = self.feature_engineer.encoders[col].transform(
                        input_data[col].astype(str)
                    )
                except ValueError:
                    # Unknown category, use most common encoding
                    input_data[f'{col}_encoded'] = 0
            
            # Select features in correct order
            X = input_data[self.feature_names]
            
            # Make prediction
            y_pred_proba = self.model.predict(X)[0]
            y_pred_class = np.argmax(y_pred_proba)
            risk_level = self.reverse_label_map[y_pred_class]
            
            return {
                'risk_level': risk_level,
                'probabilities': {
                    'Low': float(y_pred_proba[0]),
                    'Medium': float(y_pred_proba[1]),
                    'High': float(y_pred_proba[2])
                },
                'confidence': float(np.max(y_pred_proba)),
                'input': {
                    'city': city,
                    'datetime': dt.strftime('%Y-%m-%d %H:%M'),
                    'crime_type': crime_type,
                    'hour': dt.hour,
                    'day_of_week': dt.strftime('%A')
                }
            }
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
    
    def predict_batch(self, input_df):
        """
        Predict for multiple scenarios
        
        Parameters:
        -----------
        input_df : pd.DataFrame
            DataFrame with columns: city, date_time, crime_type, etc.
        
        Returns:
        --------
        pd.DataFrame : Predictions with risk levels
        """
        results = []
        for _, row in input_df.iterrows():
            result = self.predict_risk(
                city=row['city'],
                date_time=row['date_time'],
                crime_type=row.get('crime_type', 'ASSAULT'),
                victim_age=row.get('victim_age', 25),
                weapon=row.get('weapon', 'None')
            )
            results.append(result)
        
        return pd.DataFrame(results)


def demo_predictions():
    """Demonstrate prediction capabilities"""
    print("\n" + "="*60)
    print("SAFETRACK - SAFETY RISK PREDICTIONS")
    print("="*60)
    
    # Initialize predictor
    predictor = SafetyRiskPredictor()
    
    # Example scenarios
    scenarios = [
        {
            'city': 'Mumbai',
            'date_time': '2024-10-25 22:30',
            'crime_type': 'SEXUAL ASSAULT',
            'description': 'Late night in Mumbai, high-risk crime'
        },
        {
            'city': 'Delhi',
            'date_time': '2024-10-25 14:00',
            'crime_type': 'ASSAULT',
            'description': 'Afternoon in Delhi, assault case'
        },
        {
            'city': 'Bangalore',
            'date_time': '2024-10-25 10:00',
            'crime_type': 'FRAUD',
            'description': 'Morning in Bangalore, non-violent crime'
        },
        {
            'city': 'Chennai',
            'date_time': '2024-10-25 23:00',
            'crime_type': 'KIDNAPPING',
            'description': 'Late night in Chennai, kidnapping context'
        }
    ]
    
    print("\n--- PREDICTION SCENARIOS ---\n")
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\nScenario {i}: {scenario['description']}")
        print("-" * 60)
        
        result = predictor.predict_risk(
            city=scenario['city'],
            date_time=scenario['date_time'],
            crime_type=scenario['crime_type']
        )
        
        if result:
            print(f"Location: {result['input']['city']}")
            print(f"Date/Time: {result['input']['datetime']} ({result['input']['day_of_week']})")
            print(f"Hour: {result['input']['hour']}:00")
            print(f"\n🎯 PREDICTED RISK LEVEL: {result['risk_level']}")
            print(f"   Confidence: {result['confidence']:.2%}")
            print(f"\nProbabilities:")
            print(f"   Low Risk:    {result['probabilities']['Low']:.2%}")
            print(f"   Medium Risk: {result['probabilities']['Medium']:.2%}")
            print(f"   High Risk:   {result['probabilities']['High']:.2%}")
        else:
            print("❌ Prediction failed")
    
    print("\n" + "="*60)
    print("✅ PREDICTION DEMO COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    demo_predictions()
