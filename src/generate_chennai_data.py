"""
Chennai Crime Dataset Generator
Generate realistic crime data for Chennai with actual locations and coordinates
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Chennai actual locations with coordinates (lat, lon)
CHENNAI_LOCATIONS = [
    # Central Chennai
    {"area": "T. Nagar", "district": "T. Nagar", "lat": 13.0418, "lon": 80.2341, "type": "commercial"},
    {"area": "Anna Nagar", "district": "Anna Nagar", "lat": 13.0850, "lon": 80.2101, "type": "residential"},
    {"area": "Mylapore", "district": "Mylapore", "lat": 13.0339, "lon": 80.2619, "type": "residential"},
    {"area": "Adyar", "district": "Adyar", "lat": 13.0067, "lon": 80.2571, "type": "residential"},
    {"area": "Velachery", "district": "Velachery", "lat": 12.9750, "lon": 80.2199, "type": "residential"},
    
    # North Chennai
    {"area": "Royapuram", "district": "Royapuram", "lat": 13.1067, "lon": 80.2933, "type": "mixed"},
    {"area": "Tondiarpet", "district": "Tondiarpet", "lat": 13.1167, "lon": 80.2850, "type": "industrial"},
    {"area": "Perambur", "district": "Perambur", "lat": 13.1167, "lon": 80.2333, "type": "residential"},
    {"area": "Madhavaram", "district": "Madhavaram", "lat": 13.1489, "lon": 80.2314, "type": "residential"},
    {"area": "Ambattur", "district": "Ambattur", "lat": 13.1143, "lon": 80.1548, "type": "industrial"},
    
    # South Chennai
    {"area": "Guindy", "district": "Guindy", "lat": 13.0067, "lon": 80.2206, "type": "commercial"},
    {"area": "Pallavaram", "district": "Pallavaram", "lat": 12.9675, "lon": 80.1491, "type": "residential"},
    {"area": "Chromepet", "district": "Chromepet", "lat": 12.9516, "lon": 80.1462, "type": "residential"},
    {"area": "Tambaram", "district": "Tambaram", "lat": 12.9249, "lon": 80.1000, "type": "mixed"},
    {"area": "Sholinganallur", "district": "Sholinganallur", "lat": 12.9008, "lon": 80.2279, "type": "IT_hub"},
    
    # West Chennai
    {"area": "Kodambakkam", "district": "Kodambakkam", "lat": 13.0525, "lon": 80.2253, "type": "commercial"},
    {"area": "Vadapalani", "district": "Vadapalani", "lat": 13.0524, "lon": 80.2120, "type": "commercial"},
    {"area": "Ashok Nagar", "district": "Ashok Nagar", "lat": 13.0358, "lon": 80.2093, "type": "residential"},
    {"area": "KK Nagar", "district": "KK Nagar", "lat": 13.0358, "lon": 80.2007, "type": "residential"},
    {"area": "Porur", "district": "Porur", "lat": 13.0358, "lon": 80.1564, "type": "residential"},
    
    # East Chennai (OMR Corridor)
    {"area": "Thoraipakkam", "district": "Thoraipakkam", "lat": 12.9398, "lon": 80.2341, "type": "IT_hub"},
    {"area": "Perungudi", "district": "Perungudi", "lat": 12.9611, "lon": 80.2434, "type": "IT_hub"},
    {"area": "Thiruvanmiyur", "district": "Thiruvanmiyur", "lat": 12.9833, "lon": 80.2598, "type": "residential"},
    {"area": "Besant Nagar", "district": "Besant Nagar", "lat": 13.0001, "lon": 80.2668, "type": "residential"},
    {"area": "Neelankarai", "district": "Neelankarai", "lat": 12.9489, "lon": 80.2599, "type": "residential"},
    
    # Central Business District
    {"area": "George Town", "district": "George Town", "lat": 13.0900, "lon": 80.2847, "type": "commercial"},
    {"area": "Parrys", "district": "Parrys", "lat": 13.0878, "lon": 80.2839, "type": "commercial"},
    {"area": "Mount Road", "district": "Mount Road", "lat": 13.0619, "lon": 80.2570, "type": "commercial"},
    {"area": "Egmore", "district": "Egmore", "lat": 13.0732, "lon": 80.2609, "type": "commercial"},
    {"area": "Nungambakkam", "district": "Nungambakkam", "lat": 13.0594, "lon": 80.2428, "type": "commercial"},
    
    # Suburban Areas
    {"area": "Avadi", "district": "Avadi", "lat": 13.1147, "lon": 80.1018, "type": "residential"},
    {"area": "Medavakkam", "district": "Medavakkam", "lat": 12.9195, "lon": 80.1920, "type": "residential"},
    {"area": "Madipakkam", "district": "Madipakkam", "lat": 12.9626, "lon": 80.1987, "type": "residential"},
    {"area": "Nanganallur", "district": "Nanganallur", "lat": 12.9844, "lon": 80.1844, "type": "residential"},
    {"area": "Saidapet", "district": "Saidapet", "lat": 13.0211, "lon": 80.2231, "type": "mixed"},
]

# Crime types specific to women safety
CRIME_TYPES_WOMEN = [
    {"crime": "SEXUAL ASSAULT", "severity": "high", "weight": 8},
    {"crime": "ASSAULT", "severity": "high", "weight": 12},
    {"crime": "KIDNAPPING", "severity": "high", "weight": 6},
    {"crime": "DOMESTIC VIOLENCE", "severity": "high", "weight": 15},
    {"crime": "ROBBERY", "severity": "medium", "weight": 10},
    {"crime": "STALKING", "severity": "medium", "weight": 9},
    {"crime": "EVE TEASING", "severity": "medium", "weight": 14},
    {"crime": "CHAIN SNATCHING", "severity": "medium", "weight": 11},
    {"crime": "HARASSMENT", "severity": "medium", "weight": 13},
    {"crime": "MOLESTATION", "severity": "high", "weight": 7},
    {"crime": "THEFT", "severity": "low", "weight": 10},
    {"crime": "BURGLARY", "severity": "low", "weight": 8},
    {"crime": "FRAUD", "severity": "low", "weight": 6},
    {"crime": "VANDALISM", "severity": "low", "weight": 5},
]

# Weapons used
WEAPONS = [
    "None", "None", "None", "None",  # Most crimes have no weapon
    "Knife", "Blunt Object", "Other", "Firearm", "Acid"
]

# Crime domains
CRIME_DOMAINS = {
    "SEXUAL ASSAULT": "Violent Crime",
    "ASSAULT": "Violent Crime",
    "KIDNAPPING": "Violent Crime",
    "DOMESTIC VIOLENCE": "Violent Crime",
    "ROBBERY": "Violent Crime",
    "STALKING": "Other Crime",
    "EVE TEASING": "Other Crime",
    "CHAIN SNATCHING": "Violent Crime",
    "HARASSMENT": "Other Crime",
    "MOLESTATION": "Violent Crime",
    "THEFT": "Other Crime",
    "BURGLARY": "Other Crime",
    "FRAUD": "Other Crime",
    "VANDALISM": "Other Crime",
}

# Age distribution for women victims
AGE_DISTRIBUTION = list(range(16, 25)) * 4 + list(range(25, 35)) * 3 + list(range(35, 50)) * 2 + list(range(50, 70))

# Time patterns (crimes more likely at certain hours)
HIGH_RISK_HOURS = [20, 21, 22, 23, 0, 1, 2]  # 8 PM to 2 AM
MEDIUM_RISK_HOURS = [6, 7, 8, 17, 18, 19]    # Morning/evening commute
LOW_RISK_HOURS = list(range(9, 17))           # Daytime

def generate_chennai_crime_data(num_records=2000):
    """Generate realistic Chennai crime dataset"""
    
    print(f"\nGenerating {num_records} Chennai crime records...")
    print("="*60)
    
    records = []
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2024, 12, 31)
    
    # Create weighted crime list
    crime_list = []
    for crime_info in CRIME_TYPES_WOMEN:
        crime_list.extend([crime_info["crime"]] * crime_info["weight"])
    
    for i in range(num_records):
        # Random date
        days_between = (end_date - start_date).days
        random_days = random.randint(0, days_between)
        date_occurred = start_date + timedelta(days=random_days)
        
        # Time of occurrence (weighted by risk hours)
        hour_pool = HIGH_RISK_HOURS * 3 + MEDIUM_RISK_HOURS * 2 + LOW_RISK_HOURS
        hour = random.choice(hour_pool)
        minute = random.randint(0, 59)
        time_occurred = date_occurred.replace(hour=hour, minute=minute)
        
        # Report date (1-7 days after occurrence)
        report_delay = random.randint(0, 7)
        date_reported = date_occurred + timedelta(days=report_delay)
        
        # Location
        location = random.choice(CHENNAI_LOCATIONS)
        
        # Add small random offset to coordinates (within 500m)
        lat_offset = random.uniform(-0.005, 0.005)
        lon_offset = random.uniform(-0.005, 0.005)
        
        # Crime type
        crime_type = random.choice(crime_list)
        
        # Weapon
        if crime_type in ["SEXUAL ASSAULT", "ASSAULT", "ROBBERY", "KIDNAPPING"]:
            weapon = random.choice(WEAPONS[2:])  # More likely to have weapon
        else:
            weapon = random.choice(WEAPONS[:4])  # Mostly no weapon
        
        # Case closure (70% closed)
        case_closed = "Yes" if random.random() < 0.7 else "No"
        if case_closed == "Yes":
            closure_days = random.randint(15, 120)
            date_closed = date_occurred + timedelta(days=closure_days)
        else:
            date_closed = None
        
        # Police deployed
        police_deployed = random.randint(1, 20)
        
        # Victim age
        victim_age = random.choice(AGE_DISTRIBUTION)
        
        record = {
            "Report Number": i + 1,
            "Date Reported": date_reported.strftime("%d-%m-%Y %H:%M"),
            "Date of Occurrence": date_occurred.strftime("%d-%m-%Y %H:%M"),
            "Time of Occurrence": time_occurred.strftime("%d-%m-%Y %H:%M"),
            "City": "Chennai",
            "Crime Code": random.randint(100, 999),
            "Crime Description": crime_type,
            "Victim Age": victim_age,
            "Victim Gender": "F",
            "Weapon Used": weapon,
            "Crime Domain": CRIME_DOMAINS[crime_type],
            "Police Deployed": police_deployed,
            "Case Closed": case_closed,
            "Date Case Closed": date_closed.strftime("%d-%m-%Y %H:%M") if date_closed else "",
            "PdDistrict": location["district"],
            "Resolution": "ARREST" if case_closed == "Yes" else "NONE",
            "Address": f"{location['area']}, Chennai",
            "X": location["lon"] + lon_offset,  # Longitude
            "Y": location["lat"] + lat_offset,   # Latitude
        }
        
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # Print statistics
    print(f"\n✓ Generated {len(df):,} crime records")
    print(f"✓ Date range: {df['Date of Occurrence'].min()} to {df['Date of Occurrence'].max()}")
    print(f"\n--- Crime Types ---")
    print(df['Crime Description'].value_counts().head(10))
    print(f"\n--- Districts ---")
    print(df['PdDistrict'].value_counts().head(10))
    print(f"\n--- High-Risk Crimes for Women ---")
    high_risk = ["SEXUAL ASSAULT", "DOMESTIC VIOLENCE", "ASSAULT", "KIDNAPPING", "MOLESTATION"]
    for crime in high_risk:
        count = (df['Crime Description'] == crime).sum()
        print(f"  {crime}: {count:,}")
    print(f"\n--- Case Closure Rate ---")
    closure_rate = (df['Case Closed'] == 'Yes').sum() / len(df) * 100
    print(f"  Closed: {(df['Case Closed'] == 'Yes').sum():,} ({closure_rate:.1f}%)")
    print(f"  Open: {(df['Case Closed'] == 'No').sum():,} ({100-closure_rate:.1f}%)")
    
    return df


def main():
    """Generate and save Chennai crime dataset"""
    
    print("="*60)
    print("CHENNAI WOMEN SAFETY CRIME DATASET GENERATOR")
    print("="*60)
    
    # Generate 2000 records (can adjust)
    df = generate_chennai_crime_data(num_records=2000)
    
    # Save to archive folder
    output_path = "archive/chennai_crime_data.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Dataset saved to: {output_path}")
    print(f"\nDataset info:")
    print(f"  - Records: {len(df):,}")
    print(f"  - Columns: {len(df.columns)}")
    print(f"  - Female victims: 100%")
    print(f"  - With coordinates: 100%")
    print(f"  - Districts covered: {df['PdDistrict'].nunique()}")
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Load the Chennai dataset:")
    print("   python src/load_chennai_data.py")
    print("\n2. Run complete pipeline with real Chennai coordinates:")
    print("   python run_chennai_pipeline.py")
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
