"""
SafeTrack Geospatial Analysis Module
Handles spatial features, coordinate generation, and risk zone mapping
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False
    print("⚠️  H3 not available. Install with: pip install h3")


# Indian cities with approximate center coordinates (lat, lon)
CITY_COORDINATES = {
    'Mumbai': (19.0760, 72.8777),
    'Delhi': (28.7041, 77.1025),
    'Bangalore': (12.9716, 77.5946),
    'Hyderabad': (17.3850, 78.4867),
    'Ahmedabad': (23.0225, 72.5714),
    'Chennai': (13.0827, 80.2707),
    'Kolkata': (22.5726, 88.3639),
    'Pune': (18.5204, 73.8567),
    'Jaipur': (26.9124, 75.7873),
    'Surat': (21.1702, 72.8311),
    'Lucknow': (26.8467, 80.9462),
    'Kanpur': (26.4499, 80.3319),
    'Nagpur': (21.1458, 79.0882),
    'Indore': (22.7196, 75.8577),
    'Thane': (19.2183, 72.9781),
    'Bhopal': (23.2599, 77.4126),
    'Visakhapatnam': (17.6868, 83.2185),
    'Patna': (25.5941, 85.1376),
    'Vadodara': (22.3072, 73.1812),
    'Ghaziabad': (28.6692, 77.4538),
    'Ludhiana': (30.9010, 75.8573),
    'Agra': (27.1767, 78.0081),
    'Nashik': (19.9975, 73.7898),
    'Faridabad': (28.4089, 77.3178),
    'Meerut': (28.9845, 77.7064),
    'Rajkot': (22.3039, 70.8022),
    'Kalyan': (19.2403, 73.1305),
    'Vasai': (19.4612, 72.8000),
    'Varanasi': (25.3176, 82.9739),
    'Srinagar': (34.0837, 74.7973),
}


class GeospatialAnalyzer:
    """Geospatial feature engineering and analysis"""
    
    def __init__(self, h3_resolution=9):
        """
        Initialize geospatial analyzer
        
        Parameters:
        -----------
        h3_resolution : int (default=9)
            H3 hexagon resolution (9 ≈ 174m, 10 ≈ 66m, 8 ≈ 461m)
        """
        self.h3_resolution = h3_resolution
        self.city_coords = CITY_COORDINATES
        
    def add_city_center_coords(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add city center coordinates"""
        df['city_center_lat'] = df['city'].map({k: v[0] for k, v in self.city_coords.items()})
        df['city_center_lon'] = df['city'].map({k: v[1] for k, v in self.city_coords.items()})
        return df
    
    def generate_synthetic_coordinates(self, df: pd.DataFrame, 
                                       radius_km: float = 15.0) -> pd.DataFrame:
        """
        Generate synthetic coordinates within city bounds (for demo/testing)
        
        Parameters:
        -----------
        radius_km : float
            Maximum radius from city center in kilometers
        """
        print(f"\n⚠️  Generating synthetic coordinates (±{radius_km}km from city centers)")
        print("    For production, use real crime datasets with actual lat/lon!")
        
        # Add city centers first
        df = self.add_city_center_coords(df)
        
        # Generate random offsets
        n = len(df)
        
        # Random angle and distance
        angles = np.random.uniform(0, 2 * np.pi, n)
        distances_km = np.random.uniform(0, radius_km, n) * np.sqrt(np.random.uniform(0, 1, n))
        
        # Convert km to degrees (rough approximation)
        # 1 degree latitude ≈ 111 km
        # 1 degree longitude ≈ 111 km * cos(latitude)
        lat_offset = (distances_km * np.sin(angles)) / 111.0
        lon_offset = (distances_km * np.cos(angles)) / (111.0 * np.cos(np.radians(df['city_center_lat'])))
        
        # Add coordinates
        df['latitude'] = df['city_center_lat'] + lat_offset
        df['longitude'] = df['city_center_lon'] + lon_offset
        
        print(f"✓ Generated coordinates for {n:,} records")
        return df
    
    def load_real_coordinates(self, df: pd.DataFrame, 
                             lat_col: str = 'Latitude', 
                             lon_col: str = 'Longitude') -> pd.DataFrame:
        """
        Load real coordinates from dataset columns
        
        Parameters:
        -----------
        lat_col : str
            Name of latitude column in dataset
        lon_col : str
            Name of longitude column in dataset
        """
        if lat_col in df.columns and lon_col in df.columns:
            df['latitude'] = df[lat_col]
            df['longitude'] = df[lon_col]
            
            # Drop invalid coordinates
            df = df.dropna(subset=['latitude', 'longitude'])
            df = df[(df['latitude'] != 0) & (df['longitude'] != 0)]
            
            print(f"✓ Loaded real coordinates from {lat_col}, {lon_col}")
            return df
        else:
            print(f"⚠️  Columns {lat_col}, {lon_col} not found. Using synthetic coordinates.")
            return self.generate_synthetic_coordinates(df)
    
    def haversine_distance(self, lat1: float, lon1: float, 
                          lat2: float, lon2: float) -> float:
        """
        Calculate haversine distance between two points in kilometers
        """
        R = 6371  # Earth radius in km
        
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c
    
    def add_distance_to_center(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate distance from each point to city center"""
        df['distance_to_center_km'] = df.apply(
            lambda row: self.haversine_distance(
                row['latitude'], row['longitude'],
                row['city_center_lat'], row['city_center_lon']
            ) if pd.notna(row['latitude']) else np.nan,
            axis=1
        )
        return df
    
    def create_h3_hexagons(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create H3 hexagon grid cells for spatial aggregation"""
        if not H3_AVAILABLE:
            print("⚠️  H3 not available. Skipping hexagon features.")
            return df
        
        print(f"\nCreating H3 hexagons (resolution {self.h3_resolution})...")
        
        # Generate H3 index for each point
        def get_h3_cell(lat, lon):
            try:
                # Try new H3 API first
                return h3.latlng_to_cell(lat, lon, self.h3_resolution)
            except AttributeError:
                # Fallback to old API
                return h3.geo_to_h3(lat, lon, self.h3_resolution)
        
        df['h3_cell'] = df.apply(
            lambda row: get_h3_cell(row['latitude'], row['longitude'])
            if pd.notna(row['latitude']) else None,
            axis=1
        )
        
        # Count crimes per hexagon
        h3_crime_counts = df['h3_cell'].value_counts()
        df['h3_crime_count'] = df['h3_cell'].map(h3_crime_counts)
        
        # High-risk crime count per hexagon (if column exists)
        if 'is_high_risk_crime' in df.columns:
            high_risk_df = df[df['is_high_risk_crime'] == 1]
            h3_high_risk_counts = high_risk_df['h3_cell'].value_counts()
            df['h3_high_risk_count'] = df['h3_cell'].map(h3_high_risk_counts).fillna(0)
        else:
            df['h3_high_risk_count'] = 0
        
        print(f"✓ Created {df['h3_cell'].nunique():,} unique hexagon cells")
        return df
    
    def create_grid_cells(self, df: pd.DataFrame, grid_size: float = 0.01) -> pd.DataFrame:
        """
        Create simple grid cells (alternative to H3)
        
        Parameters:
        -----------
        grid_size : float
            Grid cell size in degrees (0.01 ≈ 1.1 km)
        """
        print(f"\nCreating grid cells (size: {grid_size}° ≈ {grid_size*111:.1f}km)...")
        
        # Round coordinates to create grid
        df['grid_lat'] = (df['latitude'] / grid_size).round() * grid_size
        df['grid_lon'] = (df['longitude'] / grid_size).round() * grid_size
        df['grid_cell'] = df['grid_lat'].astype(str) + '_' + df['grid_lon'].astype(str)
        
        # Count crimes per grid cell
        grid_crime_counts = df['grid_cell'].value_counts()
        df['grid_crime_count'] = df['grid_cell'].map(grid_crime_counts)
        
        # High-risk crime count per grid (if column exists)
        if 'is_high_risk_crime' in df.columns:
            high_risk_df = df[df['is_high_risk_crime'] == 1]
            grid_high_risk_counts = high_risk_df['grid_cell'].value_counts()
            df['grid_high_risk_count'] = df['grid_cell'].map(grid_high_risk_counts).fillna(0)
        else:
            df['grid_high_risk_count'] = 0
        
        print(f"✓ Created {df['grid_cell'].nunique():,} unique grid cells")
        return df
    
    def identify_hotspots(self, df: pd.DataFrame, 
                         eps_km: float = 1.0, 
                         min_samples: int = 10) -> pd.DataFrame:
        """
        Identify crime hotspots using DBSCAN clustering
        
        Parameters:
        -----------
        eps_km : float
            Maximum distance between points in a cluster (km)
        min_samples : int
            Minimum number of crimes to form a hotspot
        """
        from sklearn.cluster import DBSCAN
        
        print(f"\nIdentifying hotspots (eps={eps_km}km, min_samples={min_samples})...")
        
        # Get coordinates
        coords = df[['latitude', 'longitude']].dropna()
        
        if len(coords) < min_samples:
            print("⚠️  Not enough data for hotspot detection")
            df['hotspot_cluster'] = -1
            df['is_hotspot'] = 0
            return df
        
        # Convert km to degrees (rough approximation)
        eps_degrees = eps_km / 111.0
        
        # Run DBSCAN
        clustering = DBSCAN(eps=eps_degrees, min_samples=min_samples, metric='euclidean')
        df['hotspot_cluster'] = -1
        df.loc[coords.index, 'hotspot_cluster'] = clustering.fit_predict(coords)
        
        # Mark points in clusters (not noise)
        df['is_hotspot'] = (df['hotspot_cluster'] >= 0).astype(int)
        
        n_hotspots = df['hotspot_cluster'].max() + 1 if df['hotspot_cluster'].max() >= 0 else 0
        n_hotspot_crimes = df['is_hotspot'].sum()
        
        print(f"✓ Found {n_hotspots} hotspot clusters")
        print(f"✓ {n_hotspot_crimes:,} crimes ({n_hotspot_crimes/len(df)*100:.1f}%) in hotspots")
        
        return df
    
    def get_spatial_summary(self, df: pd.DataFrame) -> Dict:
        """Get summary statistics for spatial data"""
        summary = {
            'total_records': len(df),
            'cities': df['city'].nunique(),
            'has_coordinates': df['latitude'].notna().sum(),
            'coordinate_coverage': df['latitude'].notna().sum() / len(df) * 100,
        }
        
        if 'h3_cell' in df.columns:
            summary['h3_cells'] = df['h3_cell'].nunique()
            summary['avg_crimes_per_h3'] = df.groupby('h3_cell').size().mean()
        
        if 'grid_cell' in df.columns:
            summary['grid_cells'] = df['grid_cell'].nunique()
            summary['avg_crimes_per_grid'] = df.groupby('grid_cell').size().mean()
        
        if 'is_hotspot' in df.columns:
            summary['hotspot_count'] = df['hotspot_cluster'].max() + 1 if df['hotspot_cluster'].max() >= 0 else 0
            summary['crimes_in_hotspots'] = df['is_hotspot'].sum()
            summary['hotspot_percentage'] = df['is_hotspot'].sum() / len(df) * 100
        
        return summary
    
    def print_spatial_summary(self, df: pd.DataFrame):
        """Print spatial analysis summary"""
        summary = self.get_spatial_summary(df)
        
        print("\n" + "="*60)
        print("GEOSPATIAL ANALYSIS SUMMARY")
        print("="*60)
        print(f"\nTotal Records: {summary['total_records']:,}")
        print(f"Cities: {summary['cities']}")
        print(f"Records with Coordinates: {summary['has_coordinates']:,} ({summary['coordinate_coverage']:.1f}%)")
        
        if 'h3_cells' in summary:
            print(f"\nH3 Hexagon Cells: {summary['h3_cells']:,}")
            print(f"Avg Crimes per H3 Cell: {summary['avg_crimes_per_h3']:.1f}")
        
        if 'grid_cells' in summary:
            print(f"\nGrid Cells: {summary['grid_cells']:,}")
            print(f"Avg Crimes per Grid Cell: {summary['avg_crimes_per_grid']:.1f}")
        
        if 'hotspot_count' in summary:
            print(f"\nCrime Hotspots: {summary['hotspot_count']}")
            print(f"Crimes in Hotspots: {summary['crimes_in_hotspots']:,} ({summary['hotspot_percentage']:.1f}%)")


def main():
    """Test geospatial features"""
    print("Testing GeospatialAnalyzer...")
    
    # Load processed data
    df = pd.read_csv("data/processed.csv")
    print(f"Loaded {len(df):,} records")
    
    # Initialize analyzer
    analyzer = GeospatialAnalyzer(h3_resolution=9)
    
    # Add coordinates (synthetic for now)
    df = analyzer.generate_synthetic_coordinates(df, radius_km=15)
    
    # Add distance to center
    df = analyzer.add_distance_to_center(df)
    
    # Create spatial grids
    df = analyzer.create_grid_cells(df, grid_size=0.01)
    
    # H3 hexagons (if available)
    if H3_AVAILABLE:
        df = analyzer.create_h3_hexagons(df)
    
    # Identify hotspots
    df = analyzer.identify_hotspots(df, eps_km=0.5, min_samples=15)
    
    # Print summary
    analyzer.print_spatial_summary(df)
    
    # Save
    df.to_csv("data/processed_with_geo.csv", index=False)
    print(f"\n✓ Saved geospatial data to data/processed_with_geo.csv")


if __name__ == "__main__":
    main()
