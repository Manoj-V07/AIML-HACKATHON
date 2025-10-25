"""
SafeTrack Risk Map Visualization
Generate interactive heatmaps and risk zone maps using Folium
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    import folium
    from folium.plugins import HeatMap, MarkerCluster
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    print("⚠️  Folium not available. Install with: pip install folium")


class RiskMapVisualizer:
    """Create interactive risk maps and heatmaps"""
    
    def __init__(self):
        self.risk_colors = {
            'Low': 'green',
            'Medium': 'orange',
            'High': 'red'
        }
    
    def create_city_risk_heatmap(self, df: pd.DataFrame, city: str, 
                                 output_path: str = "output/risk_heatmap.html"):
        """
        Create interactive heatmap for a specific city
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data with latitude, longitude, risk_level
        city : str
            City name to visualize
        output_path : str
            Output HTML file path
        """
        if not FOLIUM_AVAILABLE:
            print("⚠️  Folium not installed. Cannot create maps.")
            return None
        
        print(f"\nCreating risk heatmap for {city}...")
        
        # Filter city data
        city_df = df[df['city'] == city].copy()
        
        if len(city_df) == 0:
            print(f"⚠️  No data for {city}")
            return None
        
        # Get city center
        center_lat = city_df['latitude'].mean()
        center_lon = city_df['longitude'].mean()
        
        # Create map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='OpenStreetMap'
        )
        
        # Prepare heatmap data
        heat_data = [
            [row['latitude'], row['longitude'], 
             3 if row.get('risk_level') == 'High' else 
             2 if row.get('risk_level') == 'Medium' else 1]
            for _, row in city_df.iterrows()
            if pd.notna(row['latitude']) and pd.notna(row['longitude'])
        ]
        
        # Add heatmap layer
        HeatMap(
            heat_data,
            name='Crime Risk Heatmap',
            radius=15,
            blur=20,
            max_zoom=13,
            gradient={
                0.0: 'blue',
                0.3: 'lime',
                0.6: 'yellow',
                0.8: 'orange',
                1.0: 'red'
            }
        ).add_to(m)
        
        # Add title
        title_html = f'''
        <div style="position: fixed; 
                    top: 10px; left: 50px; width: 400px; height: 60px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:16px; padding: 10px">
            <b>SafeTrack: Women Safety Risk Heatmap</b><br>
            City: {city} | Total Crimes: {len(city_df):,}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        print(f"✓ Saved heatmap to {output_path}")
        return m
    
    def create_hotspot_map(self, df: pd.DataFrame, city: str = None,
                          output_path: str = "output/hotspot_map.html"):
        """
        Create map showing crime hotspot clusters
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data with hotspot_cluster column
        city : str (optional)
            Specific city to visualize (None = all cities)
        output_path : str
            Output HTML file path
        """
        if not FOLIUM_AVAILABLE:
            print("⚠️  Folium not installed. Cannot create maps.")
            return None
        
        print(f"\nCreating hotspot map{' for ' + city if city else ''}...")
        
        # Filter data
        plot_df = df[df['city'] == city].copy() if city else df.copy()
        plot_df = plot_df[plot_df['is_hotspot'] == 1]
        
        if len(plot_df) == 0:
            print(f"⚠️  No hotspot data found")
            return None
        
        # Get center
        center_lat = plot_df['latitude'].mean()
        center_lon = plot_df['longitude'].mean()
        
        # Create map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12 if city else 5,
            tiles='OpenStreetMap'
        )
        
        # Add hotspot markers with clusters
        marker_cluster = MarkerCluster(name='Hotspot Clusters').add_to(m)
        
        # Sample points if too many
        if len(plot_df) > 500:
            plot_df = plot_df.sample(500, random_state=42)
            print(f"⚠️  Sampled 500 points for visualization")
        
        for _, row in plot_df.iterrows():
            if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                crime_type = row.get('crime_type', 'Unknown')
                date = row.get('date_occurred', 'Unknown')
                
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=5,
                    color='red',
                    fill=True,
                    fillColor='darkred',
                    fillOpacity=0.6,
                    popup=f"<b>Crime:</b> {crime_type}<br><b>Date:</b> {date}<br><b>Cluster:</b> {row.get('hotspot_cluster', 'N/A')}"
                ).add_to(marker_cluster)
        
        # Add title
        title_html = f'''
        <div style="position: fixed; 
                    top: 10px; left: 50px; width: 400px; height: 60px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:16px; padding: 10px">
            <b>SafeTrack: Crime Hotspot Clusters</b><br>
            {'City: ' + city + ' | ' if city else ''}Hotspot Crimes: {len(plot_df):,}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        print(f"✓ Saved hotspot map to {output_path}")
        return m
    
    def create_risk_zones_map(self, df: pd.DataFrame, city: str,
                             output_path: str = "output/risk_zones_map.html"):
        """
        Create map with color-coded risk zones
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data with grid cells and risk levels
        city : str
            City to visualize
        output_path : str
            Output HTML file path
        """
        if not FOLIUM_AVAILABLE:
            print("⚠️  Folium not installed. Cannot create maps.")
            return None
        
        print(f"\nCreating risk zones map for {city}...")
        
        # Filter city data
        city_df = df[df['city'] == city].copy()
        
        if len(city_df) == 0 or 'grid_cell' not in city_df.columns:
            print(f"⚠️  No grid data for {city}")
            return None
        
        # Aggregate risk by grid cell
        grid_risk = city_df.groupby('grid_cell').agg({
            'grid_lat': 'first',
            'grid_lon': 'first',
            'risk_level': lambda x: x.mode()[0] if len(x) > 0 else 'Low',
            'latitude': 'count'  # crime count
        }).reset_index()
        grid_risk.columns = ['grid_cell', 'grid_lat', 'grid_lon', 'risk_level', 'crime_count']
        
        # Get center
        center_lat = grid_risk['grid_lat'].mean()
        center_lon = grid_risk['grid_lon'].mean()
        
        # Create map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='OpenStreetMap'
        )
        
        # Add grid cells as rectangles
        grid_size = 0.01  # Should match the grid size used in geospatial.py
        
        for _, row in grid_risk.iterrows():
            lat = row['grid_lat']
            lon = row['grid_lon']
            risk = row['risk_level']
            count = row['crime_count']
            
            # Define rectangle bounds
            bounds = [
                [lat - grid_size/2, lon - grid_size/2],
                [lat + grid_size/2, lon + grid_size/2]
            ]
            
            # Color based on risk
            color = self.risk_colors.get(risk, 'gray')
            
            folium.Rectangle(
                bounds=bounds,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.4,
                weight=1,
                popup=f"<b>Risk Level:</b> {risk}<br><b>Crimes:</b> {count}"
            ).add_to(m)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 150px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
            <b>Risk Levels:</b><br>
            <i style="background:green;width:20px;height:10px;display:inline-block;"></i> Low<br>
            <i style="background:orange;width:20px;height:10px;display:inline-block;"></i> Medium<br>
            <i style="background:red;width:20px;height:10px;display:inline-block;"></i> High
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Add title
        title_html = f'''
        <div style="position: fixed; 
                    top: 10px; left: 50px; width: 400px; height: 60px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:16px; padding: 10px">
            <b>SafeTrack: Risk Zone Map</b><br>
            City: {city} | Grid Cells: {len(grid_risk)}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        print(f"✓ Saved risk zones map to {output_path}")
        return m
    
    def create_all_city_maps(self, df: pd.DataFrame, 
                            cities: list = ['Delhi', 'Mumbai', 'Bangalore']):
        """Create maps for multiple cities"""
        print("\n" + "="*60)
        print("GENERATING INTERACTIVE RISK MAPS")
        print("="*60)
        
        for city in cities:
            if city in df['city'].unique():
                # Heatmap
                self.create_city_risk_heatmap(
                    df, city, 
                    output_path=f"output/maps/{city.lower()}_heatmap.html"
                )
                
                # Hotspots
                self.create_hotspot_map(
                    df, city,
                    output_path=f"output/maps/{city.lower()}_hotspots.html"
                )
                
                # Risk zones
                self.create_risk_zones_map(
                    df, city,
                    output_path=f"output/maps/{city.lower()}_risk_zones.html"
                )
            else:
                print(f"⚠️  City '{city}' not found in dataset")
        
        print("\n✅ Map generation complete!")
        print(f"Maps saved to: output/maps/")


def main():
    """Generate risk maps from processed geospatial data"""
    print("Loading geospatial data...")
    
    # Load data with coordinates and risk levels
    df = pd.read_csv("data/features.csv")
    
    # Check if coordinates exist
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        print("⚠️  No coordinates found. Run src/geospatial.py first!")
        return
    
    # Initialize visualizer
    visualizer = RiskMapVisualizer()
    
    # Generate maps for top cities
    top_cities = df['city'].value_counts().head(3).index.tolist()
    print(f"Generating maps for: {', '.join(top_cities)}")
    
    visualizer.create_all_city_maps(df, cities=top_cities)
    
    print("\n📍 Open the HTML files in your browser to view interactive maps!")


if __name__ == "__main__":
    main()
