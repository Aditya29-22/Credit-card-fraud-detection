# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions using Random Forest Classifier.

## Project Overview

This project implements a fraud detection system that analyzes credit card transactions and identifies potentially fraudulent activities. The model is trained on the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

## Features

- **Data Analysis**: Comprehensive exploratory data analysis with visualizations
- **Machine Learning Model**: Random Forest Classifier with balanced class weights
- **Model Evaluation**: Detailed metrics including accuracy, precision, recall, F1-score, and ROC-AUC
- **Feature Importance**: Analysis of the most important features for fraud detection
- **Transaction Checker**: Interactive tool to check individual transactions
- **Dashboard**: HTML dashboard for visualizing results

## Files Description

- `credit_card_fraud_detection.py`: Main script for training the fraud detection model
- `credit_card_fraud_detection.ipynb`: Jupyter notebook version of the analysis
- `check_transaction.py`: Interactive tool to check if a transaction is fraudulent
- `credit_card_fraud_dashboard.html`: Web dashboard for visualizing results
- `fraud_detection_model.pkl`: Trained Random Forest model (generated, not in repo)
- `scaler.pkl`: StandardScaler for feature normalization (generated, not in repo)
- `data_analysis.png`: Visualization of data distribution
- `roc_curve.png`: ROC curve visualization
- `feature_importance.png`: Feature importance plot

## Requirements

Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib kagglehub
```

## Usage

### Training the Model

Run the main script to train the model:

```bash
python credit_card_fraud_detection.py
```

This will:
1. Download the dataset from Kaggle
2. Perform data analysis and visualization
3. Train a Random Forest model
4. Evaluate the model performance
5. Save the trained model and scaler

### Checking a Transaction

Use the interactive transaction checker:

```bash
python check_transaction.py
```

Or use the function programmatically:

```python
from check_transaction import check_transaction

prediction, probability, risk_level = check_transaction(
    Time=0,
    Amount=100.0,
    V_features=None  # Will use dataset averages if not provided
)
```

### Viewing the Dashboard

Open `credit_card_fraud_dashboard.html` in your web browser to view the interactive dashboard.

## Model Performance

The Random Forest model achieves:
- High accuracy in detecting fraudulent transactions
- Balanced precision and recall
- ROC-AUC score for comprehensive evaluation

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle, which contains:
- 284,807 transactions
- 28 anonymized features (V1-V28) from PCA transformation
- Time and Amount features
- Highly imbalanced dataset (~0.172% fraud cases)

## Notes

- Model files (`.pkl`) are generated when running the training script and are not included in the repository
- The dataset is automatically downloaded from Kaggle when running the scripts
- Make sure you have Kaggle credentials configured for dataset access

## License

This project is for educational purposes.

