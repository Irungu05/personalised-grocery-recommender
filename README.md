# Personalised Grocery Recommender

An interactive grocery recommendation system built on the **Instacart** dataset for **DSA 4060XA**, featuring collaborative filtering, hybrid ranking, customer segmentation, and a **Streamlit** web application for exploring recommendations and evaluation metrics.

## Features

- **Personalized Recommendations:** Generates tailored grocery product suggestions for users and shopping contexts.
- **Hybrid & Baseline Modeling:** Compares recommendation approaches and hyperparameter tuning results across model configurations.
- **Customer Segmentation:** Groups shoppers by ordering behavior and segments.
- **Interactive Streamlit App:** Lets users browse example recommendations, inspect model performance, and explore dataset insights.

## Project Structure

```text
personalised-grocery-recommender/
├── app.py                        # Streamlit application
├── recommender.py                # Recommendation models, hybrid logic, and evaluation
├── outputs/                      # Exported model artifacts and evaluation summaries
│   ├── best_params.json
│   ├── dataset_stats.json
│   ├── example_recommendations.csv
│   ├── metrics.csv
│   ├── segments.csv
│   ├── tuning.csv
│   └── tuning_hybrid.csv
├── requirements.txt
└── README.md
