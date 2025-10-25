"""
SafeTrack Feature Engineering Pipeline
Creates features for women safety risk prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from collections import defaultdict


class FeatureEngineer:
    """Engineer features for crime risk prediction"""
    
    def __init__(self):
        self.encoders = {}
        self.risk_weights = {}
        
    def create_temporal_features(self, df):
        """Create time-based risk features"""
        print("\nCreating temporal features...")
        
        # Time of day risk categories
        df['time_of_day'] = pd.cut(
            df['hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['Night', 'Morning', 'Afternoon', 'Evening'],
            include_lowest=True
        )
        
        # Weekend flag
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Late night hours (high risk)
        df['is_late_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
        
        print(f"✓ Created temporal features")
        return df
    
    def create_crime_features(self, df):
        """Create crime-type based features"""
        print("\nCreating crime-type features...")
        
        # High-risk crime categories for women
        high_risk_crimes = [
            'SEXUAL ASSAULT', 'KIDNAPPING', 'ASSAULT', 
            'ROBBERY', 'HOMICIDE', 'EXTORTION', 'STALKING'
        ]
        
        df['is_high_risk_crime'] = df['crime_type'].isin(high_risk_crimes).astype(int)
        
        # Violent crime indicator
        df['is_violent'] = (df['crime_domain'] == 'Violent Crime').astype(int)
        
        # Weapon severity score
        weapon_risk = {
            'None': 0,
            'Blunt Object': 2,
            'Knife': 3,
            'Firearm': 4,
            'Poison': 3,
            'Explosives': 4,
            'Other': 1
        }
        df['weapon_risk_score'] = df['weapon'].map(weapon_risk).fillna(0)
        
        print(f"✓ Created crime-type features")
        return df
    
    def create_location_features(self, df):
        """Create city-based risk aggregations"""
        print("\nCreating location-based features...")
        
        # City-level statistics (crime density)
        city_crime_counts = df.groupby('city').size()
        df['city_crime_count'] = df['city'].map(city_crime_counts)
        
        # City high-risk crime rate
        city_high_risk = df[df['is_high_risk_crime'] == 1].groupby('city').size()
        city_total = df.groupby('city').size()
        city_risk_rate = (city_high_risk / city_total).fillna(0)
        df['city_high_risk_rate'] = df['city'].map(city_risk_rate)
        
        print(f"✓ Created location features")
        return df
    
    def create_time_location_features(self, df):
        """Create city-time zone aggregations"""
        print("\nCreating city-time zone features...")
        
        # City + time of day crime counts
        df['city_time_key'] = df['city'] + '_' + df['time_of_day'].astype(str)
        city_time_counts = df.groupby('city_time_key').size()
        df['city_time_crime_count'] = df['city_time_key'].map(city_time_counts)
        
        # City + hour crime counts
        df['city_hour_key'] = df['city'] + '_H' + df['hour'].astype(str)
        city_hour_counts = df.groupby('city_hour_key').size()
        df['city_hour_crime_count'] = df['city_hour_key'].map(city_hour_counts)
        
        print(f"✓ Created city-time zone features")
        return df
    
    def create_risk_score(self, df):
        """Create composite risk score for labeling"""
        print("\nCreating composite risk scores...")
        
        # Weighted risk score
        df['risk_score'] = (
            df['is_high_risk_crime'] * 3 +
            df['is_violent'] * 2 +
            df['weapon_risk_score'] * 1.5 +
            df['is_late_night'] * 1 +
            df['city_high_risk_rate'] * 10 +
            (1 - df['case_closed_binary']) * 0.5  # Unsolved cases indicate higher risk area
        )
        
        print(f"✓ Created risk scores (range: {df['risk_score'].min():.2f} - {df['risk_score'].max():.2f})")
        return df
    
    def create_risk_labels(self, df):
        """Create Low/Medium/High risk labels"""
        print("\nCreating risk level labels...")
        
        # Use quantiles for balanced classes
        df['risk_level'] = pd.qcut(
            df['risk_score'],
            q=3,
            labels=['Low', 'Medium', 'High'],
            duplicates='drop'
        )
        
        print(f"✓ Risk level distribution:")
        print(df['risk_level'].value_counts().sort_index())
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical variables"""
        print("\nEncoding categorical features...")
        
        categorical_cols = ['city', 'crime_type', 'weapon', 'crime_domain', 'time_of_day']
        
        for col in categorical_cols:
            if fit:
                self.encoders[col] = LabelEncoder()
                df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col].astype(str))
            else:
                df[f'{col}_encoded'] = self.encoders[col].transform(df[col].astype(str))
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        return df
    
    def get_feature_columns(self):
        """Return list of feature columns for modeling"""
        return [
            'hour', 'day_of_week', 'month', 'is_weekend', 'is_late_night',
            'victim_age', 'weapon_risk_score', 'police_deployed',
            'is_high_risk_crime', 'is_violent', 'case_closed_binary',
            'city_crime_count', 'city_high_risk_rate',
            'city_time_crime_count', 'city_hour_crime_count',
            'city_encoded', 'crime_type_encoded', 'weapon_encoded',
            'crime_domain_encoded', 'time_of_day_encoded'
        ]
    
    def transform(self, df, fit=True):
        """Apply all transformations"""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING PIPELINE")
        print("="*60)
        
        df = df.copy()
        df = self.create_temporal_features(df)
        df = self.create_crime_features(df)
        df = self.create_location_features(df)
        df = self.create_time_location_features(df)
        df = self.create_risk_score(df)
        df = self.create_risk_labels(df)
        df = self.encode_categorical(df, fit=fit)
        
        print(f"\n✅ Feature engineering complete!")
        print(f"Total features: {len(self.get_feature_columns())}")
        
        return df


def main():
    """Main execution for feature engineering"""
    # Load processed data
    input_path = Path("data/processed.csv")
    output_path = Path("data/features.csv")
    
    print(f"Loading processed data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Parse dates (needed for feature engineering)
    df['date_occurred'] = pd.to_datetime(df['date_occurred'])
    df['time_occurred'] = pd.to_datetime(df['time_occurred'])
    
    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.transform(df, fit=True)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(output_path, index=False)
    print(f"\n✓ Saved features to {output_path}")
    
    # Save feature engineer for later use
    import joblib
    models_path = Path('models')
    models_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(engineer, 'models/feature_engineer.pkl')
    print(f"✓ Saved feature engineer to models/feature_engineer.pkl")


if __name__ == "__main__":
    main()
