import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="World Energy Consumption Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_processor import DataProcessor
from visualizations import Visualizer
from forecasting import Forecaster

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function"""
    
    # Title and description
    st.markdown('<h1 class="main-header">⚡ World Energy Consumption Analysis</h1>', unsafe_allow_html=True)
    st.markdown("""
    Welcome to the World Energy Consumption Analysis Dashboard! This application allows you to:
    - Upload and analyze global energy consumption data
    - Visualize energy trends and patterns
    - Perform correlation analysis
    - Forecast future energy consumption
    - Download processed datasets
    """)
    
    # Sidebar for navigation and filters
    st.sidebar.title("🔧 Controls")
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None
    
    # File upload section
    st.markdown('<h2 class="sub-header">📁 Data Upload</h2>', unsafe_allow_html=True)
    
    # Expected columns information
    with st.expander("📋 Expected CSV Format", expanded=False):
        st.markdown("""
        Your CSV file should contain the following columns:
        - **Country**: Name of the country
        - **Year**: Year of data
        - **Total_Energy_Consumption**: Total energy consumption
        - **Coal**: Coal consumption
        - **Oil**: Oil consumption
        - **Natural_Gas**: Natural gas consumption
        - **Nuclear**: Nuclear energy consumption
        - **Hydro**: Hydroelectric energy consumption
        - **Solar**: Solar energy consumption
        - **Wind**: Wind energy consumption
        - **Other_Renewables**: Other renewable energy sources
        - **GDP**: Gross Domestic Product
        - **Population**: Population count
        """)
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="Upload a CSV file containing world energy consumption data"
    )
    
    if uploaded_file is not None:
        try:
            # Load and validate data
            processor = DataProcessor()
            data = processor.load_and_validate_data(uploaded_file)
            
            if data is not None:
                st.session_state.data = data
                st.success(f"✅ Data loaded successfully! {len(data)} rows and {len(data.columns)} columns.")
                
                # Process the data
                processed_data = processor.preprocess_data(data)
                st.session_state.processed_data = processed_data
                
                # Show data preview
                with st.expander("👀 Data Preview", expanded=False):
                    st.dataframe(processed_data.head(10))
                
                # Display analysis sections
                display_analysis_sections(processed_data)
                
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
    else:
        st.info("👆 Please upload a CSV file to begin analysis")

def display_analysis_sections(data):
    """Display all analysis sections"""
    
    # Initialize visualizer and forecaster
    visualizer = Visualizer()
    forecaster = Forecaster()
    
    # Sidebar filters
    st.sidebar.markdown("### 🎛️ Filters")
    
    # Country filter
    countries = sorted(data['Country'].unique())
    selected_countries = st.sidebar.multiselect(
        "Select Countries",
        countries,
        default=countries[:5] if len(countries) > 5 else countries
    )
    
    # Year filter
    min_year = int(data['Year'].min())
    max_year = max(int(data['Year'].max()), 2024)  # Extend to at least 2024
    year_range = st.sidebar.slider(
        "Select Year Range",
        min_year, max_year,
        (min_year, max_year)
    )
    
    # Filter data based on selections
    filtered_data = data[
        (data['Country'].isin(selected_countries)) &
        (data['Year'] >= year_range[0]) &
        (data['Year'] <= year_range[1])
    ]
    
    if filtered_data.empty:
        st.warning("⚠️ No data available for the selected filters. Please adjust your selection.")
        return
    
    # Data Summary Section
    st.markdown('<h2 class="sub-header">📊 Data Summary</h2>', unsafe_allow_html=True)
    display_data_summary(filtered_data)
    
    # Visualizations Section
    st.markdown('<h2 class="sub-header">📈 Visualizations</h2>', unsafe_allow_html=True)
    display_visualizations(filtered_data, visualizer)
    
    # Correlation Analysis Section
    st.markdown('<h2 class="sub-header">🔗 Correlation Analysis</h2>', unsafe_allow_html=True)
    display_correlation_analysis(filtered_data, visualizer)
    
    # Forecasting Section
    st.markdown('<h2 class="sub-header">🔮 Energy Consumption Forecasting</h2>', unsafe_allow_html=True)
    display_forecasting_section(data, forecaster)
    
    # Download Section
    st.markdown('<h2 class="sub-header">💾 Download Processed Data</h2>', unsafe_allow_html=True)
    display_download_section(data)

def display_data_summary(data):
    """Display data summary statistics"""
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(data):,}")
    
    with col2:
        st.metric("Countries", f"{data['Country'].nunique()}")
    
    with col3:
        st.metric("Years Covered", f"{data['Year'].nunique()}")
    
    with col4:
        avg_consumption = data['Total_Energy_Consumption'].mean()
        st.metric("Avg Energy Consumption", f"{avg_consumption:.2f}")
    
    # Summary statistics
    with st.expander("📋 Detailed Statistics", expanded=False):
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        summary_stats = data[numeric_cols].describe()
        st.dataframe(summary_stats)

def display_visualizations(data, visualizer):
    """Display all visualizations"""
    
    # Global energy consumption over time
    st.subheader("🌍 Global Energy Consumption Trends")
    global_trend_fig = visualizer.plot_global_energy_trend(data)
    st.plotly_chart(global_trend_fig, use_container_width=True, key="global_trend")
    
    # Top energy consuming countries
    st.subheader("🏆 Top Energy Consuming Countries")
    col1, col2 = st.columns([3, 1])
    
    with col2:
        top_n = st.selectbox("Number of top countries", [5, 10, 15, 20], index=1)
        available_years = sorted(data['Year'].unique(), reverse=True)
        # Extend year options to include up to 2024 if not present
        if 2024 not in available_years:
            available_years = [2024] + available_years
        selected_year = st.selectbox(
            "Select Year",
            available_years
        )
    
    with col1:
        top_countries_fig = visualizer.plot_top_countries(data, selected_year, top_n)
        st.plotly_chart(top_countries_fig, use_container_width=True, key="top_countries")
    
    # Energy sources breakdown
    st.subheader("⚡ Energy Sources Over Time")
    energy_sources_fig = visualizer.plot_energy_sources_over_time(data)
    st.plotly_chart(energy_sources_fig, use_container_width=True, key="energy_sources")
    
    # Energy source pie chart
    col1, col2 = st.columns([3, 1])
    
    with col2:
        pie_available_years = sorted(data['Year'].unique(), reverse=True)
        # Extend year options to include up to 2024 if not present
        if 2024 not in pie_available_years:
            pie_available_years = [2024] + pie_available_years
        pie_year = st.selectbox(
            "Year for Energy Mix",
            pie_available_years,
            key="pie_year"
        )
    
    with col1:
        st.subheader(f"🥧 Energy Mix for {pie_year}")
        pie_fig = visualizer.plot_energy_mix_pie(data, pie_year)
        st.plotly_chart(pie_fig, use_container_width=True, key="energy_mix_pie")
    
    # Energy per capita analysis
    st.subheader("👥 Energy Consumption Per Capita")
    per_capita_fig = visualizer.plot_energy_per_capita(data)
    st.plotly_chart(per_capita_fig, use_container_width=True, key="per_capita")
    
    # Additional Visualizations
    st.subheader("📊 Advanced Analytics")
    
    # Tabs for different advanced visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Bubble Chart", "Treemap", "Radar Chart", "Energy Intensity", "Growth Analysis"])
    
    with tab1:
        st.subheader("💫 Energy vs GDP Bubble Chart")
        bubble_fig = visualizer.plot_energy_bubble_chart(data)
        st.plotly_chart(bubble_fig, use_container_width=True, key="bubble_chart")
    
    with tab2:
        col1, col2 = st.columns([3, 1])
        
        with col2:
            treemap_available_years = sorted(data['Year'].unique(), reverse=True)
            if 2024 not in treemap_available_years:
                treemap_available_years = [2024] + treemap_available_years
            treemap_year = st.selectbox(
                "Year for Treemap",
                treemap_available_years,
                key="treemap_year"
            )
        
        with col1:
            st.subheader(f"🌳 Energy Sources Treemap ({treemap_year})")
            treemap_fig = visualizer.plot_energy_source_treemap(data, treemap_year)
            st.plotly_chart(treemap_fig, use_container_width=True, key="treemap_chart")
    
    with tab3:
        col1, col2 = st.columns([3, 1])
        
        with col2:
            radar_available_years = sorted(data['Year'].unique(), reverse=True)
            if 2024 not in radar_available_years:
                radar_available_years = [2024] + radar_available_years
            radar_year = st.selectbox(
                "Year for Radar",
                radar_available_years,
                key="radar_year"
            )
            
            radar_countries = st.multiselect(
                "Countries for Comparison",
                sorted(data['Country'].unique()),
                default=sorted(data['Country'].unique())[:5],
                key="radar_countries"
            )
        
        with col1:
            if radar_countries:
                st.subheader(f"🎯 Country Comparison Radar ({radar_year})")
                radar_fig = visualizer.plot_country_comparison_radar(data, radar_countries, radar_year)
                st.plotly_chart(radar_fig, use_container_width=True, key="radar_chart")
            else:
                st.info("Select countries to display radar chart")
    
    with tab4:
        st.subheader("⚡ Energy Intensity Analysis")
        intensity_fig = visualizer.plot_energy_intensity_scatter(data)
        st.plotly_chart(intensity_fig, use_container_width=True, key="intensity_chart")
        
        with st.expander("About Energy Intensity"):
            st.markdown("""
            **Energy Intensity** measures how much energy a country uses per unit of GDP.
            - **Lower values** indicate more energy-efficient economies
            - **Higher values** suggest energy-intensive economic activities
            - The color represents the renewable energy percentage
            """)
    
    with tab5:
        col1, col2 = st.columns([3, 1])
        
        with col2:
            growth_top_n = st.selectbox(
                "Top N Countries",
                [10, 15, 20],
                index=1,
                key="growth_top_n"
            )
        
        with col1:
            st.subheader(f"📈 Energy Growth Rate Analysis (Top {growth_top_n})")
            growth_fig = visualizer.plot_energy_growth_rate_analysis(data, growth_top_n)
            st.plotly_chart(growth_fig, use_container_width=True, key="growth_chart")
        
        with st.expander("About Growth Rate Analysis"):
            st.markdown("""
            **Growth Rate Analysis** shows the annual percentage change in energy consumption.
            - Calculated as compound annual growth rate over available data period
            - **Positive values** indicate increasing energy consumption
            - **Negative values** indicate decreasing energy consumption
            """)

def display_correlation_analysis(data, visualizer):
    """Display correlation analysis"""
    
    st.write("Analyze relationships between different energy and economic indicators.")
    
    # Correlation matrix
    correlation_fig = visualizer.plot_correlation_matrix(data)
    st.plotly_chart(correlation_fig, use_container_width=True, key="correlation_matrix")
    
    # Key insights
    with st.expander("🔍 Correlation Insights", expanded=True):
        corr_matrix = data[['Total_Energy_Consumption', 'GDP', 'Population', 
                          'Renewable_Percentage', 'Energy_Per_Capita']].corr()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Energy vs GDP Correlation",
                f"{corr_matrix.loc['Total_Energy_Consumption', 'GDP']:.3f}"
            )
            st.metric(
                "Energy vs Population Correlation",
                f"{corr_matrix.loc['Total_Energy_Consumption', 'Population']:.3f}"
            )
        
        with col2:
            st.metric(
                "Renewable % vs GDP Correlation",
                f"{corr_matrix.loc['Renewable_Percentage', 'GDP']:.3f}"
            )
            st.metric(
                "Energy Per Capita vs GDP Correlation",
                f"{corr_matrix.loc['Energy_Per_Capita', 'GDP']:.3f}"
            )

def display_forecasting_section(data, forecaster):
    """Display forecasting section"""
    
    st.write("Forecast future energy consumption using time series analysis.")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        # Country selection for forecasting
        forecast_country = st.selectbox(
            "Select Country for Forecasting",
            sorted(data['Country'].unique())
        )
        
        # Show data availability for selected country
        country_years = data[data['Country'] == forecast_country]['Year'].nunique()
        st.info(f"Available data points for {forecast_country}: {country_years} years")
        
        forecast_years = st.slider(
            "Years to Forecast",
            1, 10, 5
        )
        
        if st.button("🔮 Generate Forecast"):
            with st.spinner("Generating forecast..."):
                try:
                    forecast_fig = forecaster.forecast_energy_consumption(
                        data, forecast_country, forecast_years
                    )
                    st.session_state.forecast_fig = forecast_fig
                    st.success("✅ Forecast generated successfully!")
                except Exception as e:
                    st.error(f"❌ Error generating forecast: {str(e)}")
    
    with col1:
        if 'forecast_fig' in st.session_state:
            st.plotly_chart(st.session_state.forecast_fig, use_container_width=True, key="forecast_chart")
        else:
            st.info("👆 Select a country and click 'Generate Forecast' to see predictions")

def display_download_section(data):
    """Display download section"""
    
    st.write("Download the processed dataset with calculated metrics.")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.info("The processed dataset includes additional calculated columns: Renewable_Total, Renewable_Percentage, and Energy_Per_Capita")
        
        # Show dataset statistics
        with st.expander("Dataset Summary"):
            st.write(f"**Total Records:** {len(data):,}")
            st.write(f"**Countries:** {data['Country'].nunique()}")
            st.write(f"**Year Range:** {data['Year'].min()} - {data['Year'].max()}")
            st.write(f"**Total Columns:** {len(data.columns)}")
    
    with col2:
        # Convert dataframe to CSV
        csv_buffer = BytesIO()
        data.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        st.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name="processed_energy_data.csv",
            mime="text/csv"
        )
    
    with col3:
        # Convert dataframe to JSON
        json_data = data.to_json(orient='records', indent=2)
        
        st.download_button(
            label="📄 Download JSON",
            data=json_data,
            file_name="processed_energy_data.json",
            mime="application/json"
        )

if __name__ == "__main__":
    main()
