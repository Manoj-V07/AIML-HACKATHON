"""
Load Chennai Crime Dataset with Real Coordinates
Process Chennai-specific crime data for women safety analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime


class ChennaiDataLoader:
    """Load and process Chennai crime data with actual coordinates"""
    
    def __init__(self, data_path: str = "archive/chennai_crime_data.csv"):
        self.data_path = Path(data_path)
        self.df = None
        
    def load_data(self):
        """Load Chennai crime CSV"""
        print(f"\nLoading Chennai crime data from {self.data_path}...")
        
        if not self.data_path.exists():
            print(f"❌ File not found: {self.data_path}")
            print(f"\nGenerate the dataset first:")
            print(f"  python src/generate_chennai_data.py")
            return None
        
        self.df = pd.read_csv(self.data_path)
        print(f"✓ Loaded {len(self.df):,} records")
        print(f"✓ Columns: {list(self.df.columns)}")
        return self
    
    def parse_dates(self):
        """Parse date columns"""
        print("\nParsing dates...")
        
        # Parse dates
        self.df['date_occurred'] = pd.to_datetime(
            self.df['Date of Occurrence'], 
            format='%d-%m-%Y %H:%M',
            errors='coerce'
        )
        
        self.df['time_occurred'] = pd.to_datetime(
            self.df['Time of Occurrence'],
            format='%d-%m-%Y %H:%M',
            errors='coerce'
        )
        
        # Extract temporal features
        self.df['year'] = self.df['date_occurred'].dt.year
        self.df['month'] = self.df['date_occurred'].dt.month
        self.df['day_of_week'] = self.df['date_occurred'].dt.dayofweek
        self.df['hour'] = self.df['time_occurred'].dt.hour
        
        # Drop invalid dates
        before = len(self.df)
        self.df = self.df.dropna(subset=['date_occurred', 'time_occurred'])
        print(f"✓ Parsed dates (dropped {before - len(self.df)} invalid rows)")
        
        return self
    
    def process_coordinates(self):
        """Process X/Y coordinates (longitude/latitude)"""
        print("\nProcessing coordinates...")
        
        # Rename X,Y to longitude/latitude
        self.df['longitude'] = self.df['X']
        self.df['latitude'] = self.df['Y']
        
        # Validate Chennai coordinates
        # Chennai bounds: Lat 12.8-13.3, Lon 80.0-80.3
        before = len(self.df)
        self.df = self.df[
            (self.df['latitude'] >= 12.8) & (self.df['latitude'] <= 13.3) &
            (self.df['longitude'] >= 80.0) & (self.df['longitude'] <= 80.3)
        ]
        
        print(f"✓ Valid Chennai coordinates: {len(self.df):,} records")
        if before > len(self.df):
            print(f"  (Removed {before - len(self.df)} out-of-bounds coordinates)")
        
        print(f"✓ Coordinate range:")
        print(f"  Latitude:  [{self.df['latitude'].min():.4f}, {self.df['latitude'].max():.4f}]")
        print(f"  Longitude: [{self.df['longitude'].min():.4f}, {self.df['longitude'].max():.4f}]")
        
        return self
    
    def clean_data(self):
        """Clean and standardize data"""
        print("\nCleaning data...")
        
        # Standardize column names
        self.df.rename(columns={
            'Crime Code': 'crime_code',
            'Crime Description': 'crime_type',
            'Victim Age': 'victim_age',
            'Victim Gender': 'victim_gender',
            'Weapon Used': 'weapon',
            'Crime Domain': 'crime_domain',
            'Police Deployed': 'police_deployed',
            'Case Closed': 'case_closed',
            'City': 'city',
            'PdDistrict': 'district',
            'Address': 'address',
        }, inplace=True)
        
        # Handle missing values
        self.df['victim_age'].fillna(self.df['victim_age'].median(), inplace=True)
        self.df['weapon'].fillna('None', inplace=True)
        self.df['police_deployed'].fillna(0, inplace=True)
        
        # Convert case_closed to binary
        self.df['case_closed_binary'] = (self.df['case_closed'] == 'Yes').astype(int)
        
        # Ensure all are female victims
        self.df = self.df[self.df['victim_gender'] == 'F'].copy()
        
        print(f"✓ Cleaned data: {len(self.df):,} records ready")
        return self
    
    def get_statistics(self):
        """Print dataset statistics"""
        print("\n" + "="*60)
        print("CHENNAI CRIME DATASET - WOMEN SAFETY ANALYSIS")
        print("="*60)
        
        print(f"\nTotal Records: {len(self.df):,}")
        print(f"All Female Victims: 100%")
        print(f"Date Range: {self.df['date_occurred'].min()} to {self.df['date_occurred'].max()}")
        print(f"City: Chennai")
        
        print("\n--- Top Crime Types ---")
        print(self.df['crime_type'].value_counts().head(10))
        
        print("\n--- Districts/Areas ---")
        print(self.df['district'].value_counts().head(15))
        
        print("\n--- Crime Domains ---")
        print(self.df['crime_domain'].value_counts())
        
        print("\n--- High-Risk Crime Types for Women ---")
        high_risk = ['SEXUAL ASSAULT', 'DOMESTIC VIOLENCE', 'ASSAULT', 
                     'KIDNAPPING', 'MOLESTATION', 'STALKING', 'EVE TEASING']
        for crime in high_risk:
            count = (self.df['crime_type'] == crime).sum()
            if count > 0:
                pct = count / len(self.df) * 100
                print(f"  {crime}: {count:,} ({pct:.1f}%)")
        
        print("\n--- Temporal Distribution ---")
        print("Crimes by Hour:")
        hour_dist = self.df['hour'].value_counts().sort_index()
        for hour in [0, 6, 12, 18, 22]:
            if hour in hour_dist.index:
                print(f"  {hour:02d}:00 - {count:,} crimes")
        
        print("\n--- Coordinates ---")
        print(f"Records with valid coordinates: {self.df['latitude'].notna().sum():,} (100%)")
        print(f"Average location: ({self.df['latitude'].mean():.4f}, {self.df['longitude'].mean():.4f})")
        
        print("\n--- Case Closure ---")
        closure_rate = self.df['case_closed_binary'].mean() * 100
        print(f"Closed cases: {self.df['case_closed_binary'].sum():,} ({closure_rate:.1f}%)")
        print(f"Open cases: {(1 - self.df['case_closed_binary']).sum():,} ({100-closure_rate:.1f}%)")
        
        return self
    
    def save_processed_data(self, output_path: str = "data/chennai_processed.csv"):
        """Save processed data"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.df.to_csv(output_path, index=False)
        print(f"\n✓ Saved processed Chennai data to {output_path}")
        return self
    
    def get_dataframe(self):
        """Return processed dataframe"""
        return self.df


def main():
    """Main execution"""
    print("="*60)
    print("CHENNAI CRIME DATA LOADER")
    print("="*60)
    
    # Check if dataset exists
    data_path = Path("archive/chennai_crime_data.csv")
    if not data_path.exists():
        print(f"\n❌ Chennai dataset not found at: {data_path}")
        print(f"\nPlease generate it first:")
        print(f"  python src/generate_chennai_data.py")
        return
    
    # Load and process
    loader = ChennaiDataLoader()
    
    if loader.load_data():
        loader.parse_dates() \
              .process_coordinates() \
              .clean_data() \
              .get_statistics() \
              .save_processed_data()
        
        print("\n✅ Chennai data loading complete!")
        print(f"\nProcessed data saved to: data/chennai_processed.csv")
        print(f"Records: {len(loader.df):,}")
        print(f"With coordinates: {loader.df['latitude'].notna().sum():,} (100%)")
        
        print("\n" + "="*60)
        print("NEXT STEP: Run Chennai-specific pipeline")
        print("="*60)
        print("  python run_chennai_pipeline.py")
        print("="*60)


if __name__ == "__main__":
    main()
