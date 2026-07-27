# Sales Prediction Model 📈

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green.svg)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7+-yellow.svg)

An end-to-end Data Science and Machine Learning project predicting retail sales units using historical sales data, pricing, competitor analysis, and seasonal trends. Built with Python and Scikit-learn.

## 📌 Project Overview
This project simulates a real-world retail environment where sales are driven by base pricing, promotional discounts, competitor pricing, foot traffic, and holiday seasonality. The goal is to build a robust regression model capable of forecasting weekly unit sales to help optimize inventory and promotional strategies.

### Key Features Engineered:
- **`effective_price`**: Actual price post-discount.
- **`price_gap`**: Difference between our price and competitor's price.
- **`season`**: Meteorological season mappings (Winter, Spring, Summer, Autumn).
- **`is_holiday_season`**: Binary indicator for high-volume periods (Nov-Dec).

## 🧠 Machine Learning Pipeline
The project implements a complete ML pipeline including:
1. **Data Generation**: Generates 5,000 records of synthetic but highly realistic retail sales data.
2. **Preprocessing**: Handles missing values, performs feature engineering, and applies one-hot encoding for categorical variables.
3. **Exploratory Data Analysis (EDA)**: Produces comprehensive statistical visualizations (distributions, correlation heatmaps, feature comparisons).
4. **Model Training**: Evaluates three distinct algorithms using 5-fold cross-validation:
   - Linear Regression (Baseline)
   - Random Forest Regressor
   - Gradient Boosting Regressor (Best Performer)
5. **Inference**: An inference script for generating predictions on new, unseen data batches.

## 📊 Exploratory Data Analysis (EDA)
Comprehensive EDA plots are automatically generated and saved to `outputs/plots/`. Key insights include:
- **Price vs Sales**: Clear negative correlation between base price and sales volume.
- **Discount Impact**: Higher discount percentages strongly drive sales unit growth.
- **Holiday Surge**: Significant uplift in average sales units during November and December.

## 🚀 How to Run

### 1. Clone the repository and install dependencies
```bash
git clone https://github.com/vaibhav343343/Building-a-Sales-Prediction-Model-with-Python-and-Scikit-learn.git
cd Building-a-Sales-Prediction-Model-with-Python-and-Scikit-learn
pip install -r requirements.txt
```

### 2. Execute the Pipeline
You can run the full pipeline sequentially:
```bash
python src/generate_data.py
python src/preprocess.py
python src/eda.py
python src/train.py
```

### 3. Run Inference on New Data
Test the trained model with sample inputs:
```bash
python src/predict.py
```

## 📁 Repository Structure
```text
├── data/
│   ├── raw/                 # Generated raw sales data
│   └── processed/           # Cleaned and encoded data for training
├── outputs/
│   ├── models/              # Pickled trained models (best_model.pkl)
│   ├── plots/               # Automatically generated EDA & evaluation plots
│   └── reports/             # CSV reports for model performance metrics
├── src/
│   ├── generate_data.py     # Data synthesis script
│   ├── preprocess.py        # Feature engineering and cleaning
│   ├── eda.py               # Exploratory Data Analysis plotting
│   ├── train.py             # Model training, CV, and evaluation
│   └── predict.py           # Inference script for new predictions
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

## 📈 Model Performance
Based on the hold-out test set (20% of data):
| Model | RMSE | MAE | R² Score |
|-------|------|-----|----------|
| **Gradient Boosting** | **~24.1** | **~19.3** | **0.95+** |
| Random Forest | ~26.5 | ~20.8 | 0.94+ |
| Linear Regression | ~24.9 | ~19.9 | 0.95+ |

*(Note: Exact metrics may vary slightly due to the randomized data generation seed, though overall physics remain constant).*

## 👨‍💻 Author
**Vaibhav Sudrik**
- **Email:** [vaibhavsudrik2005@gmail.com](mailto:vaibhavsudrik2005@gmail.com)
- **GitHub:** [vaibhav343343](https://github.com/vaibhav343343)
