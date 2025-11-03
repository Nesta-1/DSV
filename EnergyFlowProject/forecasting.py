import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import Prophet, fall back to simple linear extrapolation if not available
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    # Do not call Streamlit APIs at import time; defer messaging to runtime

class Forecaster:
    """Class for energy consumption forecasting"""
    
    def __init__(self):
        self.prophet_available = PROPHET_AVAILABLE
        # Silent fallback: no Streamlit warnings during initialization
    
    def forecast_energy_consumption(self, data, country, forecast_years=5):
        """
        Forecast energy consumption for a specific country
        
        Args:
            data (pandas.DataFrame): Historical energy data
            country (str): Country to forecast
            forecast_years (int): Number of years to forecast
            
        Returns:
            plotly.graph_objects.Figure: Forecast visualization
        """
        # Filter data for the specific country
        country_data = data[data['Country'] == country].copy()
        
        if country_data.empty:
            raise ValueError(f"No data available for {country}")
        
        # Sort by year and remove duplicates
        country_data = country_data.sort_values('Year').drop_duplicates(subset=['Year'])
        
        if len(country_data) < 3:
            raise ValueError(f"Insufficient data for {country}. Need at least 3 years of data.")
        
        if self.prophet_available:
            return self._forecast_with_prophet(country_data, country, forecast_years)
        else:
            return self._forecast_with_linear_extrapolation(country_data, country, forecast_years)
    
    def _forecast_with_prophet(self, country_data, country, forecast_years):
        """
        Use Prophet for time series forecasting
        
        Args:
            country_data (pandas.DataFrame): Country-specific data
            country (str): Country name
            forecast_years (int): Years to forecast
            
        Returns:
            plotly.graph_objects.Figure: Forecast plot
        """
        try:
            # Prepare data for Prophet
            prophet_data = pd.DataFrame({
                'ds': pd.to_datetime(country_data['Year'], format='%Y'),
                'y': country_data['Total_Energy_Consumption']
            })
            
            # Initialize and fit Prophet model
            model = Prophet(
                yearly_seasonality=False,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=0.05
            )
            
            model.fit(prophet_data)
            
            # Create future dataframe
            future_years = pd.date_range(
                start=prophet_data['ds'].max() + pd.DateOffset(years=1),
                periods=forecast_years,
                freq='YS'
            )
            
            future_df = pd.DataFrame({'ds': list(prophet_data['ds']) + list(future_years)})
            
            # Make forecast
            forecast = model.predict(future_df)
            
            # Create visualization
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=prophet_data['ds'],
                y=prophet_data['y'],
                mode='lines+markers',
                name='Historical Data',
                line=dict(color='blue', width=2),
                marker=dict(size=6)
            ))
            
            # Forecast
            forecast_start_idx = len(prophet_data)
            fig.add_trace(go.Scatter(
                x=forecast['ds'][forecast_start_idx:],
                y=forecast['yhat'][forecast_start_idx:],
                mode='lines+markers',
                name='Forecast',
                line=dict(color='red', width=2, dash='dash'),
                marker=dict(size=6)
            ))
            
            # Confidence intervals
            fig.add_trace(go.Scatter(
                x=forecast['ds'][forecast_start_idx:],
                y=forecast['yhat_upper'][forecast_start_idx:],
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast['ds'][forecast_start_idx:],
                y=forecast['yhat_lower'][forecast_start_idx:],
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(255,0,0,0.2)',
                fill='tonexty',
                name='Confidence Interval',
                hoverinfo='skip'
            ))
            
            fig.update_layout(
                title=f'Energy Consumption Forecast for {country} (Prophet Model)',
                xaxis_title='Year',
                yaxis_title='Total Energy Consumption',
                height=500,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error with Prophet forecasting: {str(e)}")
            return self._forecast_with_linear_extrapolation(country_data, country, forecast_years)
    
    def _forecast_with_linear_extrapolation(self, country_data, country, forecast_years):
        """
        Use simple linear extrapolation for forecasting
        
        Args:
            country_data (pandas.DataFrame): Country-specific data
            country (str): Country name
            forecast_years (int): Years to forecast
            
        Returns:
            plotly.graph_objects.Figure: Forecast plot
        """
        # Prepare data
        years = country_data['Year'].values
        consumption = country_data['Total_Energy_Consumption'].values
        
        # Fit linear trend
        coefficients = np.polyfit(years, consumption, 1)
        trend_line = np.poly1d(coefficients)
        
        # Generate future years
        last_year = years.max()
        future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
        
        # Make predictions
        historical_fitted = trend_line(years)
        future_predictions = trend_line(future_years)
        
        # Calculate confidence intervals (simple approach)
        residuals = consumption - historical_fitted
        std_error = np.std(residuals)
        confidence_interval = 1.96 * std_error  # 95% confidence interval
        
        # Create visualization
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=years,
            y=consumption,
            mode='lines+markers',
            name='Historical Data',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ))
        
        # Historical trend
        fig.add_trace(go.Scatter(
            x=years,
            y=historical_fitted,
            mode='lines',
            name='Historical Trend',
            line=dict(color='green', width=1, dash='dot')
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=future_years,
            y=future_predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', width=2, dash='dash'),
            marker=dict(size=6)
        ))
        
        # Confidence intervals
        fig.add_trace(go.Scatter(
            x=future_years,
            y=future_predictions + confidence_interval,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=future_years,
            y=future_predictions - confidence_interval,
            mode='lines',
            line=dict(width=0),
            fillcolor='rgba(255,0,0,0.2)',
            fill='tonexty',
            name='Confidence Interval',
            hoverinfo='skip'
        ))
        
        fig.update_layout(
            title=f'Energy Consumption Forecast for {country} (Linear Extrapolation)',
            xaxis_title='Year',
            yaxis_title='Total Energy Consumption',
            height=500,
            hovermode='x unified'
        )
        
        return fig
    
    def get_forecast_summary(self, data, country, forecast_years=5):
        """
        Get summary statistics for the forecast
        
        Args:
            data (pandas.DataFrame): Historical data
            country (str): Country to analyze
            forecast_years (int): Years to forecast
            
        Returns:
            dict: Forecast summary statistics
        """
        country_data = data[data['Country'] == country].copy()
        
        if country_data.empty:
            return None
        
        country_data = country_data.sort_values('Year').drop_duplicates(subset=['Year'])
        
        # Calculate growth rate
        if len(country_data) >= 2:
            recent_years = country_data.tail(5)  # Last 5 years
            if len(recent_years) >= 2:
                growth_rate = (
                    (recent_years['Total_Energy_Consumption'].iloc[-1] / 
                     recent_years['Total_Energy_Consumption'].iloc[0]) ** 
                    (1 / (len(recent_years) - 1)) - 1
                ) * 100
            else:
                growth_rate = 0
        else:
            growth_rate = 0
        
        summary = {
            'country': country,
            'data_points': len(country_data),
            'year_range': f"{country_data['Year'].min()}-{country_data['Year'].max()}",
            'latest_consumption': country_data['Total_Energy_Consumption'].iloc[-1],
            'average_growth_rate': growth_rate,
            'forecast_period': f"{country_data['Year'].max() + 1}-{country_data['Year'].max() + forecast_years}"
        }
        
        return summary
    
    def compare_countries_forecast(self, data, countries, forecast_years=5):
        """
        Compare forecasts for multiple countries
        
        Args:
            data (pandas.DataFrame): Historical data
            countries (list): List of countries to compare
            forecast_years (int): Years to forecast
            
        Returns:
            plotly.graph_objects.Figure: Comparison plot
        """
        fig = go.Figure()
        
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
        
        for i, country in enumerate(countries[:10]):  # Limit to 10 countries for readability
            try:
                country_data = data[data['Country'] == country].copy()
                
                if country_data.empty or len(country_data) < 3:
                    continue
                
                country_data = country_data.sort_values('Year').drop_duplicates(subset=['Year'])
                
                # Simple linear extrapolation for comparison
                years = country_data['Year'].values
                consumption = country_data['Total_Energy_Consumption'].values
                
                coefficients = np.polyfit(years, consumption, 1)
                trend_line = np.poly1d(coefficients)
                
                last_year = years.max()
                future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
                future_predictions = trend_line(future_years)
                
                color = colors[i % len(colors)]
                
                # Historical data
                fig.add_trace(go.Scatter(
                    x=years,
                    y=consumption,
                    mode='lines+markers',
                    name=f'{country} (Historical)',
                    line=dict(color=color, width=2),
                    marker=dict(size=4)
                ))
                
                # Forecast
                fig.add_trace(go.Scatter(
                    x=future_years,
                    y=future_predictions,
                    mode='lines+markers',
                    name=f'{country} (Forecast)',
                    line=dict(color=color, width=2, dash='dash'),
                    marker=dict(size=4)
                ))
                
            except Exception as e:
                continue
        
        fig.update_layout(
            title=f'Energy Consumption Forecast Comparison',
            xaxis_title='Year',
            yaxis_title='Total Energy Consumption',
            height=600,
            hovermode='x unified'
        )
        
        return fig
