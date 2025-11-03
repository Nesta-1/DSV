import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

class Visualizer:
    """Class for creating interactive visualizations"""
    
    def __init__(self):
        # Color palette for consistent styling
        self.color_palette = px.colors.qualitative.Set3
        self.energy_source_colors = {
            'Coal': '#2C3E50',
            'Oil': '#E74C3C',
            'Natural_Gas': '#3498DB',
            'Nuclear': '#F39C12',
            'Renewable_Total': '#27AE60'
        }
    
    def plot_global_energy_trend(self, data):
        """
        Create line chart showing global energy consumption over time
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive line chart
        """
        # Aggregate global consumption by year
        global_data = data.groupby('Year')['Total_Energy_Consumption'].sum().reset_index()
        
        fig = px.line(
            global_data,
            x='Year',
            y='Total_Energy_Consumption',
            title='Global Energy Consumption Trends Over Time',
            labels={
                'Total_Energy_Consumption': 'Total Energy Consumption',
                'Year': 'Year'
            }
        )
        
        fig.update_traces(
            line=dict(width=3, color='#1f77b4'),
            marker=dict(size=6)
        )
        
        fig.update_layout(
            hovermode='x unified',
            showlegend=False,
            height=400
        )
        
        return fig
    
    def plot_top_countries(self, data, year, top_n=10):
        """
        Create bar chart of top energy consuming countries for a specific year
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            year (int): Year to analyze
            top_n (int): Number of top countries to show
            
        Returns:
            plotly.graph_objects.Figure: Interactive bar chart
        """
        # Filter data for the specific year
        year_data = data[data['Year'] == year].copy()
        
        if year_data.empty:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text=f"No data available for year {year}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        # Get top countries
        top_countries = year_data.nlargest(top_n, 'Total_Energy_Consumption')
        
        fig = px.bar(
            top_countries,
            x='Total_Energy_Consumption',
            y='Country',
            orientation='h',
            title=f'Top {top_n} Energy Consuming Countries in {year}',
            labels={
                'Total_Energy_Consumption': 'Total Energy Consumption',
                'Country': 'Country'
            },
            color='Total_Energy_Consumption',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def plot_energy_sources_over_time(self, data):
        """
        Create stacked area chart showing energy sources over time
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive stacked area chart
        """
        # Aggregate by year
        energy_sources = ['Coal', 'Oil', 'Natural_Gas', 'Nuclear', 'Renewable_Total']
        yearly_data = data.groupby('Year')[energy_sources].sum().reset_index()
        
        fig = go.Figure()
        
        for source in energy_sources:
            if source in yearly_data.columns:
                fig.add_trace(go.Scatter(
                    x=yearly_data['Year'],
                    y=yearly_data[source],
                    mode='lines',
                    stackgroup='one',
                    name=source.replace('_', ' '),
                    line=dict(color=self.energy_source_colors.get(source, '#1f77b4'))
                ))
        
        fig.update_layout(
            title='Global Energy Sources Over Time (Stacked)',
            xaxis_title='Year',
            yaxis_title='Energy Consumption',
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def plot_energy_mix_pie(self, data, year):
        """
        Create pie chart showing energy source distribution for a specific year
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            year (int): Year to analyze
            
        Returns:
            plotly.graph_objects.Figure: Interactive pie chart
        """
        # Filter and aggregate data for the specific year
        year_data = data[data['Year'] == year]
        
        if year_data.empty:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text=f"No data available for year {year}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        energy_sources = ['Coal', 'Oil', 'Natural_Gas', 'Nuclear', 'Renewable_Total']
        energy_totals = year_data[energy_sources].sum()
        
        # Remove zero values
        energy_totals = energy_totals[energy_totals > 0]
        
        fig = px.pie(
            values=energy_totals.values,
            names=[name.replace('_', ' ') for name in energy_totals.index],
            title=f'Global Energy Mix in {year}',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        
        return fig
    
    def plot_energy_per_capita(self, data):
        """
        Create scatter plot showing energy consumption per capita vs GDP
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive scatter plot
        """
        # Use most recent year available for each country
        latest_data = data.loc[data.groupby('Country')['Year'].idxmax()]
        
        # Remove outliers for better visualization
        q99_energy = latest_data['Energy_Per_Capita'].quantile(0.99)
        q99_gdp = latest_data['GDP'].quantile(0.99)
        
        filtered_data = latest_data[
            (latest_data['Energy_Per_Capita'] <= q99_energy) &
            (latest_data['GDP'] <= q99_gdp)
        ]
        
        fig = px.scatter(
            filtered_data,
            x='GDP',
            y='Energy_Per_Capita',
            size='Population',
            color='Renewable_Percentage',
            hover_name='Country',
            hover_data=['Year'],
            title='Energy Consumption Per Capita vs GDP (Latest Available Year)',
            labels={
                'GDP': 'GDP',
                'Energy_Per_Capita': 'Energy Per Capita',
                'Renewable_Percentage': 'Renewable %'
            },
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=500)
        
        return fig
    
    def plot_correlation_matrix(self, data):
        """
        Create correlation heatmap for numeric variables
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive heatmap
        """
        # Select numeric columns for correlation analysis
        numeric_cols = [
            'Total_Energy_Consumption', 'Coal', 'Oil', 'Natural_Gas', 
            'Nuclear', 'Hydro', 'Solar', 'Wind', 'Other_Renewables',
            'GDP', 'Population', 'Renewable_Total', 'Renewable_Percentage', 
            'Energy_Per_Capita'
        ]
        
        # Filter to available columns
        available_cols = [col for col in numeric_cols if col in data.columns]
        correlation_data = data[available_cols]
        
        # Calculate correlation matrix
        corr_matrix = correlation_data.corr()
        
        # Create heatmap
        fig = px.imshow(
            corr_matrix,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            color_continuous_scale='RdBu',
            aspect='auto',
            title='Correlation Matrix of Energy and Economic Indicators'
        )
        
        # Add correlation values as text
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                fig.add_annotation(
                    x=j, y=i,
                    text=str(round(corr_matrix.iloc[i, j], 2)),
                    showarrow=False,
                    font=dict(color="white" if abs(corr_matrix.iloc[i, j]) > 0.5 else "black")
                )
        
        fig.update_layout(
            height=600,
            xaxis={'side': 'bottom'},
            xaxis_title="",
            yaxis_title=""
        )
        
        return fig
    
    def plot_country_energy_trend(self, data, country):
        """
        Create line chart showing energy consumption trend for a specific country
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            country (str): Country name
            
        Returns:
            plotly.graph_objects.Figure: Interactive line chart
        """
        country_data = data[data['Country'] == country].sort_values('Year')
        
        if country_data.empty:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text=f"No data available for {country}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        fig = px.line(
            country_data,
            x='Year',
            y='Total_Energy_Consumption',
            title=f'Energy Consumption Trend for {country}',
            labels={
                'Total_Energy_Consumption': 'Total Energy Consumption',
                'Year': 'Year'
            },
            markers=True
        )
        
        fig.update_traces(line=dict(width=3))
        fig.update_layout(height=400)
        
        return fig
    
    def plot_renewable_percentage_trend(self, data):
        """
        Create line chart showing renewable percentage trends for top countries
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive line chart
        """
        # Get top 10 countries by latest renewable percentage
        latest_renewables = data.loc[data.groupby('Country')['Year'].idxmax()]
        top_renewable_countries = latest_renewables.nlargest(10, 'Renewable_Percentage')['Country'].tolist()
        
        # Filter data for these countries
        filtered_data = data[data['Country'].isin(top_renewable_countries)]
        
        fig = px.line(
            filtered_data,
            x='Year',
            y='Renewable_Percentage',
            color='Country',
            title='Renewable Energy Percentage Trends (Top 10 Countries)',
            labels={
                'Renewable_Percentage': 'Renewable Percentage (%)',
                'Year': 'Year'
            }
        )
        
        fig.update_layout(
            height=500,
            hovermode='x unified'
        )
        
        return fig
    
    def plot_energy_bubble_chart(self, data):
        """
        Create bubble chart showing energy consumption vs GDP with population as size
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive bubble chart
        """
        # Use latest year data for each country
        latest_data = data.loc[data.groupby('Country')['Year'].idxmax()]
        
        # Remove outliers for better visualization
        q95_energy = latest_data['Total_Energy_Consumption'].quantile(0.95)
        q95_gdp = latest_data['GDP'].quantile(0.95)
        
        filtered_data = latest_data[
            (latest_data['Total_Energy_Consumption'] <= q95_energy) &
            (latest_data['GDP'] <= q95_gdp) &
            (latest_data['Population'] > 0)
        ]
        
        fig = px.scatter(
            filtered_data,
            x='GDP',
            y='Total_Energy_Consumption',
            size='Population',
            color='Renewable_Percentage',
            hover_name='Country',
            hover_data=['Year', 'Energy_Per_Capita'],
            title='Energy Consumption vs GDP (Bubble Size = Population)',
            labels={
                'GDP': 'GDP (Billions USD)',
                'Total_Energy_Consumption': 'Total Energy Consumption',
                'Renewable_Percentage': 'Renewable %'
            },
            color_continuous_scale='viridis',
            size_max=60
        )
        
        fig.update_layout(height=500)
        return fig
    
    def plot_energy_source_treemap(self, data, year):
        """
        Create treemap showing energy source distribution
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            year (int): Year to analyze
            
        Returns:
            plotly.graph_objects.Figure: Interactive treemap
        """
        year_data = data[data['Year'] == year]
        
        if year_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                text=f"No data available for year {year}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        energy_sources = ['Coal', 'Oil', 'Natural_Gas', 'Nuclear', 'Renewable_Total']
        energy_totals = year_data[energy_sources].sum()
        energy_totals = energy_totals[energy_totals > 0]
        
        fig = px.treemap(
            values=energy_totals.values,
            names=[name.replace('_', ' ') for name in energy_totals.index],
            title=f'Energy Sources Distribution in {year} (Treemap)'
        )
        
        fig.update_layout(height=400)
        return fig
    
    def plot_country_comparison_radar(self, data, countries, year):
        """
        Create radar chart comparing countries across multiple energy metrics
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            countries (list): List of countries to compare
            year (int): Year to analyze
            
        Returns:
            plotly.graph_objects.Figure: Interactive radar chart
        """
        year_data = data[(data['Year'] == year) & (data['Country'].isin(countries))]
        
        if year_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                text=f"No data available for selected countries in {year}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        # Normalize metrics for better comparison (0-100 scale)
        metrics = ['Total_Energy_Consumption', 'Renewable_Percentage', 'Energy_Per_Capita', 'GDP']
        available_metrics = [m for m in metrics if m in year_data.columns]
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        
        for i, country in enumerate(countries[:5]):  # Limit to 5 countries for readability
            country_data = year_data[year_data['Country'] == country]
            if country_data.empty:
                continue
            
            values = []
            labels = []
            
            for metric in available_metrics:
                if metric == 'Renewable_Percentage':
                    # Already in percentage
                    val = country_data[metric].iloc[0]
                else:
                    # Normalize to 0-100 scale based on all countries
                    max_val = year_data[metric].max()
                    min_val = year_data[metric].min()
                    if max_val > min_val:
                        val = ((country_data[metric].iloc[0] - min_val) / (max_val - min_val)) * 100
                    else:
                        val = 50
                
                values.append(val)
                labels.append(metric.replace('_', ' '))
            
            # Close the radar chart
            values.append(values[0])
            labels.append(labels[0])
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=labels,
                fill='toself',
                name=country,
                line_color=colors[i % len(colors)]
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )),
            showlegend=True,
            title=f'Country Comparison Radar Chart ({year})',
            height=500
        )
        
        return fig
    
    def plot_energy_intensity_scatter(self, data):
        """
        Create scatter plot showing energy intensity vs economic development
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            
        Returns:
            plotly.graph_objects.Figure: Interactive scatter plot
        """
        # Calculate energy intensity (energy per GDP)
        latest_data = data.loc[data.groupby('Country')['Year'].idxmax()].copy()
        latest_data['Energy_Intensity'] = np.where(
            latest_data['GDP'] > 0,
            latest_data['Total_Energy_Consumption'] / latest_data['GDP'],
            0
        )
        
        # Remove outliers
        q95_intensity = latest_data['Energy_Intensity'].quantile(0.95)
        q95_gdp = latest_data['GDP'].quantile(0.95)
        
        filtered_data = latest_data[
            (latest_data['Energy_Intensity'] <= q95_intensity) &
            (latest_data['GDP'] <= q95_gdp) &
            (latest_data['Energy_Intensity'] > 0)
        ]
        
        fig = px.scatter(
            filtered_data,
            x='GDP',
            y='Energy_Intensity',
            size='Population',
            color='Renewable_Percentage',
            hover_name='Country',
            hover_data=['Year', 'Total_Energy_Consumption'],
            title='Energy Intensity vs Economic Development',
            labels={
                'GDP': 'GDP (Billions USD)',
                'Energy_Intensity': 'Energy Intensity (Energy/GDP)',
                'Renewable_Percentage': 'Renewable %'
            },
            color_continuous_scale='RdYlBu_r'
        )
        
        fig.update_layout(height=500)
        return fig
    
    def plot_energy_growth_rate_analysis(self, data, top_n=15):
        """
        Create bar chart showing energy consumption growth rates
        
        Args:
            data (pandas.DataFrame): Energy consumption data
            top_n (int): Number of countries to show
            
        Returns:
            plotly.graph_objects.Figure: Interactive bar chart
        """
        # Calculate growth rates for each country
        growth_rates = []
        
        for country in data['Country'].unique():
            country_data = data[data['Country'] == country].sort_values('Year')
            if len(country_data) >= 5:  # Need at least 5 years of data
                first_5_years = country_data.head(5)['Total_Energy_Consumption'].mean()
                last_5_years = country_data.tail(5)['Total_Energy_Consumption'].mean()
                
                if first_5_years > 0:
                    growth_rate = ((last_5_years / first_5_years) ** (1/10) - 1) * 100
                    growth_rates.append({
                        'Country': country,
                        'Growth_Rate': growth_rate,
                        'Latest_Consumption': country_data['Total_Energy_Consumption'].iloc[-1]
                    })
        
        if not growth_rates:
            fig = go.Figure()
            fig.add_annotation(
                text="Insufficient data for growth rate analysis",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        growth_df = pd.DataFrame(growth_rates)
        
        # Get top countries by absolute growth rate
        top_growth = growth_df.nlargest(top_n, 'Growth_Rate')
        
        fig = px.bar(
            top_growth,
            x='Growth_Rate',
            y='Country',
            orientation='h',
            title=f'Energy Consumption Growth Rates (Top {top_n} Countries)',
            labels={
                'Growth_Rate': 'Annual Growth Rate (%)',
                'Country': 'Country'
            },
            color='Growth_Rate',
            color_continuous_scale='RdYlGn'
        )
        
        fig.update_layout(
            height=500,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
