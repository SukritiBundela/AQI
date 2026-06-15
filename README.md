# Air QualityAnalysis — India

An end-to-end data analytics project that examines air pollution trends across major Indian cities using real-world environmental data. The project 
covers the complete analytics workflow—from data collection and processing to visualization, forecasting, and interactive dashboards.

# Why I Built This

Air pollution remains one of India's most significant public health challenges, yet air-quality data is often difficult for the public to interpret.
This project was created to transform raw pollution measurements into actionable insights by identifying seasonal trends, comparing cities, 
assessing health risks, and forecasting future air-quality conditions.

# Project Overview

This project:

* Collects air-quality data from the OpenAQ API
* Calculates AQI using CPCB standards
* Cleans and transforms environmental data
* Stores processed data in SQLite
* Performs exploratory data analysis (EDA)
* Forecasts future AQI conditions using machine learning
* Presents insights through an interactive Streamlit dashboard

# Data Pipeline

OpenAQ API → Data Collection → AQI Calculation → Data Cleaning & Transformation → SQLite → Machine Learning → Streamlit Dashboard

# Key Findings

* Kanpur recorded the highest pollution levels among the monitored cities, with an average AQI of 216 (Poor category), while Mumbai maintained the cleanest air quality with an average AQI of 61.

* Winter was the most polluted season, with average AQI levels reaching 186 compared to just 76 during the monsoon, demonstrating a strong seasonal effect on air quality.

* Monsoon conditions significantly improved air quality, producing the lowest pollution levels across all cities due to reduced particulate concentrations.

* Several Tier-2 cities, including Kanpur, Patna, and Lucknow, experienced worse air quality than major metropolitan areas, highlighting the need for broader pollution-monitoring and mitigation efforts.




# Getting Started

# Prerequisites
- Python 3.10+
- OpenAQ API key (free at https://explore.openaq.org/register)

# Installation
git clone https://github.com/SukritiBundela/AQI.git 
cd AQI 
# Create virtual environment 
python -m venv venv 
# Activate environment (Windows) 
venv\Scripts\activate 
# Install dependencies 
pip install -r requirements.txt 
# Create environment file 
copy .env.example .env

# Run
python run_pipeline.py
streamlit run dashboard/app.py


