 Malaria Outbreak Forecast Dashboard (V2)
A Predictive Surveillance Tool for Climate-Sensitive Disease Management

 Project Overview
In many humanitarian contexts, malaria response is reactive—driven by cases already arriving at clinics. This project aims to shift that paradigm to proactive surveillance. By integrating real-time weather data with historical malaria trends, this tool uses machine learning to forecast outbreak risks before they occur.

This project was developed as a technical capstone during my MSc at the London School of Hygiene & Tropical Medicine (LSHTM) to address data-lag challenges in the East African border regions (Sudan, Uganda, Kenya).

🚀 Key Features
Machine Learning Engine: Utilizes a Random Forest Regressor to analyze the non-linear relationship between climate variables and malaria transmission.

Climate Integration: Automated fetching of temperature and precipitation data for high-burden districts including Arua, Busia, Gulu, and Kisumu.

Interactive Visualization: A Streamlit-based dashboard allowing health officers to visualize 7-day and 30-day forecast trends.

Actionable Insights: Provides risk-stratification to help NGOs and Ministries of Health optimize the distribution of Long-Lasting Insecticidal Nets (LLINs) and Indoor Residual Spraying (IRS) resources.

Technical Stack
Language: Python 3.10+

Libraries: Pandas, NumPy, Scikit-learn (Modeling), Streamlit (UI), Requests (API Data Fetching).

Data Sources: Historical malaria incidence data enriched with open-source meteorological data.

📈 Public Health Impact
Effective malaria control requires timing. By predicting "spikes" based on rainfall patterns and humidity levels, this tool supports:

Early Warning Systems (EWS): Alerting community health workers to mobilize 2-3 weeks before a surge.

Resource Optimization: Preventing stock-outs of ACTs and RDTs by forecasting demand.

Climate Adaptation: Directly addressing how climate change alters the geographic footprint of vector-borne diseases.

📖 How to Run
Clone the repo: git clone https://github.com/osamamed35-lgtm/malaria-dashboard-v2

Install requirements: pip install -r requirements.txt

Run the dashboard: streamlit run malaria_forecast_dashboard.py
