# World Energy Consumption Analysis

## Overview

This is a comprehensive data science web application built with Streamlit for analyzing global energy consumption patterns. The application provides interactive visualizations, statistical analysis, and forecasting capabilities for energy consumption data across different countries and time periods. Users can upload CSV files containing energy consumption data and explore various aspects including renewable energy trends, per capita consumption, correlations with economic indicators, and future consumption forecasts.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit-based single-page application with sidebar navigation
- **Layout**: Wide layout configuration with expandable sidebar for filters and controls
- **Styling**: Custom CSS styling with responsive design and consistent color schemes
- **Interactivity**: Real-time filtering and dynamic chart updates based on user selections

### Backend Architecture
- **Modular Design**: Object-oriented architecture with separate classes for different functionalities
  - `DataProcessor`: Handles data loading, validation, and preprocessing
  - `Visualizer`: Manages all chart creation and visualization logic
  - `Forecaster`: Implements time series forecasting capabilities
- **Data Processing Pipeline**: Sequential processing from upload → validation → preprocessing → analysis
- **Error Handling**: Comprehensive validation at each stage with user-friendly error messages

### Data Processing Layer
- **Validation**: Strict column requirement checking and data type validation
- **Preprocessing**: Automated handling of missing values, duplicate removal, and calculated field generation
- **Feature Engineering**: Dynamic calculation of renewable percentages and per capita metrics
- **Data Aggregation**: Country-level and global-level aggregations for different visualization needs

### Visualization System
- **Primary Library**: Plotly for interactive charts with fallback to matplotlib/seaborn
- **Chart Types**: Line charts, bar charts, stacked area charts, pie charts, heatmaps, and choropleth maps
- **Color Management**: Consistent color palette system across all visualizations
- **Responsive Design**: Charts automatically adjust to container sizes and user selections

### Forecasting Engine
- **Primary Method**: Facebook Prophet for advanced time series forecasting
- **Fallback Method**: Linear extrapolation when Prophet is unavailable
- **Error Handling**: Graceful degradation with appropriate user warnings
- **Validation**: Minimum data requirements checking before forecasting attempts

### State Management
- **Session State**: Streamlit's built-in session state for maintaining user selections
- **Caching**: Implicit caching through Streamlit's component system
- **Data Persistence**: Temporary data storage during user session

## External Dependencies

### Core Libraries
- **streamlit**: Web application framework and UI components
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations and array operations
- **plotly**: Interactive visualization library (primary)
- **matplotlib/seaborn**: Statistical visualization (secondary/fallback)

### Optional Dependencies
- **prophet**: Advanced time series forecasting (with graceful fallback)
- **scipy**: Statistical computations and correlations

### Data Requirements
- **Input Format**: CSV files with specific column structure
- **Required Columns**: Country, Year, Total_Energy_Consumption, Coal, Oil, Natural_Gas, Nuclear, Hydro, Solar, Wind, Other_Renewables, GDP, Population
- **Data Validation**: Automatic validation of column presence and data integrity

### Browser Compatibility
- **Modern Browsers**: Chrome, Firefox, Safari, Edge
- **JavaScript**: Required for Plotly interactivity
- **File Upload**: Browser-based file handling capabilities