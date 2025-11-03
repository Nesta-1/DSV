import pandas as pd
import numpy as np
import streamlit as st

class DataProcessor:
    """Class for handling data loading, validation, and preprocessing"""
    
    def __init__(self):
        self.required_columns = [
            'Country', 'Year', 'Total_Energy_Consumption', 'Coal', 'Oil', 
            'Natural_Gas', 'Nuclear', 'Hydro', 'Solar', 'Wind', 
            'Other_Renewables', 'GDP', 'Population'
        ]
    
    def load_and_validate_data(self, uploaded_file):
        """
        Load CSV file and validate required columns
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            pandas.DataFrame: Validated data or None if validation fails
        """
        try:
            # Read CSV file
            data = pd.read_csv(uploaded_file)
            
            # Check for required columns
            missing_columns = [col for col in self.required_columns if col not in data.columns]
            
            if missing_columns:
                st.error(f"❌ Missing required columns: {', '.join(missing_columns)}")
                st.info("Please ensure your CSV file contains all required columns as specified in the format guide.")
                return None
            
            # Basic validation
            if len(data) == 0:
                st.error("❌ The uploaded file is empty.")
                return None
            
            # Check for duplicate rows
            if data.duplicated().sum() > 0:
                st.warning(f"⚠️ Found {data.duplicated().sum()} duplicate rows. They will be removed during preprocessing.")
            
            return data
            
        except Exception as e:
            st.error(f"❌ Error reading CSV file: {str(e)}")
            return None
    
    def preprocess_data(self, data):
        """
        Preprocess the data: handle missing values, calculate new columns
        
        Args:
            data (pandas.DataFrame): Raw data
            
        Returns:
            pandas.DataFrame: Preprocessed data
        """
        # Make a copy to avoid modifying original data
        processed_data = data.copy()
        
        # Remove duplicate rows
        processed_data = processed_data.drop_duplicates()
        
        # Handle missing values
        processed_data = self._handle_missing_values(processed_data)
        
        # Ensure numeric columns are properly formatted
        processed_data = self._format_numeric_columns(processed_data)
        
        # Calculate additional columns
        processed_data = self._calculate_additional_columns(processed_data)
        
        # Sort by Country and Year for better organization
        processed_data = processed_data.sort_values(['Country', 'Year']).reset_index(drop=True)
        
        return processed_data
    
    def _handle_missing_values(self, data):
        """Handle missing values according to business rules"""
        
        # Energy source columns - fill with 0
        energy_columns = ['Coal', 'Oil', 'Natural_Gas', 'Nuclear', 'Hydro', 
                         'Solar', 'Wind', 'Other_Renewables', 'Total_Energy_Consumption']
        
        for col in energy_columns:
            if col in data.columns:
                data[col] = data[col].fillna(0)
        
        # GDP and Population - use forward fill within each country
        economic_columns = ['GDP', 'Population']
        
        for col in economic_columns:
            if col in data.columns:
                data[col] = data.groupby('Country')[col].fillna(method='ffill')
                # If still NaN after forward fill, use backward fill
                data[col] = data.groupby('Country')[col].fillna(method='bfill')
                # If still NaN, fill with median value for that country
                data[col] = data.groupby('Country')[col].transform(
                    lambda x: x.fillna(x.median())
                )
        
        return data
    
    def _format_numeric_columns(self, data):
        """Ensure numeric columns are properly formatted"""
        
        numeric_columns = [col for col in self.required_columns if col not in ['Country']]
        
        for col in numeric_columns:
            if col in data.columns:
                # Convert to numeric, coercing errors to NaN
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Ensure Year is integer
        if 'Year' in data.columns:
            data['Year'] = data['Year'].astype(int)
        
        return data
    
    def _calculate_additional_columns(self, data):
        """Calculate additional derived columns"""
        
        # Calculate Renewable_Total
        renewable_columns = ['Hydro', 'Solar', 'Wind', 'Other_Renewables']
        available_renewable_cols = [col for col in renewable_columns if col in data.columns]
        
        if available_renewable_cols:
            data['Renewable_Total'] = data[available_renewable_cols].sum(axis=1)
        else:
            data['Renewable_Total'] = 0
        
        # Calculate Renewable_Percentage
        data['Renewable_Percentage'] = np.where(
            data['Total_Energy_Consumption'] > 0,
            (data['Renewable_Total'] / data['Total_Energy_Consumption']) * 100,
            0
        )
        
        # Calculate Energy_Per_Capita
        data['Energy_Per_Capita'] = np.where(
            data['Population'] > 0,
            data['Total_Energy_Consumption'] / data['Population'],
            0
        )
        
        # Ensure calculated columns are non-negative
        calculated_columns = ['Renewable_Total', 'Renewable_Percentage', 'Energy_Per_Capita']
        for col in calculated_columns:
            data[col] = np.maximum(data[col], 0)
        
        return data
    
    def get_data_quality_report(self, data):
        """
        Generate a data quality report
        
        Args:
            data (pandas.DataFrame): Dataset to analyze
            
        Returns:
            dict: Data quality metrics
        """
        report = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'missing_values': data.isnull().sum().to_dict(),
            'duplicate_rows': data.duplicated().sum(),
            'countries_count': data['Country'].nunique() if 'Country' in data.columns else 0,
            'year_range': {
                'min': data['Year'].min() if 'Year' in data.columns else None,
                'max': data['Year'].max() if 'Year' in data.columns else None
            }
        }
        
        return report
