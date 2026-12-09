# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques. It addresses the challenge of highly imbalanced transaction data by applying SMOTE, training multiple classification models, and optimizing the classification threshold to improve fraud detection performance.

An interactive Streamlit application is developed to allow users to upload transaction data and receive fraud predictions.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Imbalanced Data Handling:** SMOTE (imbalanced-learn)
- **Model Deployment:** Streamlit
- **Model Serialization:** Joblib / Pickle
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git, GitHub

## Machine Learning Workflow

1. **Data Loading:** Loaded the credit card transaction dataset.
2. **Exploratory Data Analysis:** Analyzed transaction distributions, class imbalance, and feature relationships.
3. **Data Preprocessing:** Prepared the data for model training.
4. **Handling Class Imbalance:** Applied SMOTE to balance the training dataset.
5. **Model Training:** Trained and compared multiple classification algorithms.
6. **Hyperparameter Tuning:** Optimized the XGBoost model.
7. **Threshold Optimization:** Selected a classification threshold to improve fraud detection performance.
8. **Model Evaluation:** Evaluated the final model using precision, recall, and F1-score.
9. **Deployment:** Developed an interactive Streamlit application for fraud prediction.

## Machine Learning Models Implemented

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Best Model Performance

The tuned XGBoost model achieved the following results at the optimized classification threshold:

| Evaluation Metric | Score |
|---|---:|
| Precision | 90.11% |
| Recall | 83.67% |
| F1-score | 86.77% |
| Classification Threshold | 0.90 |

These results demonstrate the model's ability to identify fraudulent transactions while balancing precision and recall.

## Streamlit Application

The project includes an interactive Streamlit application that allows users to:

- Upload credit card transaction CSV files.
- Generate fraud predictions for transactions.
- Identify potentially fraudulent transactions.
- View prediction results.

The application uses the saved trained model and supporting files to generate predictions without retraining the model.

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
├── Credit_Card_Fraud_Detection.ipynb
├── fraud_detection_model.pkl
├── fraud_feature_columns.pkl
├── fraud_threshold.pkl
├── fraud_test_data.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

This project uses the publicly available **Credit Card Fraud Detection** dataset from Kaggle.

**Dataset Source:**  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains 284,807 credit card transactions, including legitimate and fraudulent transactions.

The dataset is highly imbalanced, making fraud detection a challenging classification problem.

### Dataset Instructions

1. Visit the Kaggle dataset link.
2. Download the `creditcard.csv` file.
3. Place the dataset in your project directory.
4. Open the Jupyter Notebook.
5. Update the dataset path if required.
6. Run the notebook cells to reproduce the analysis and model training.

**Note:** The original dataset is not included in this repository. A sample test CSV is provided separately for testing the Streamlit application.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Integrate real-time transaction monitoring.
- Explore additional machine learning algorithms.
- Improve model generalization using diverse transaction datasets.
- Enhance the application with interactive fraud analytics and visualizations.

## Application Screenshots

### Fraud Prediction Results
![Fraud Predictions](screenshots/fraud_predictions.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)


## Live Demo
[Launch Credit Card Fraud Detection App](https://credit-card-fraud-detection-machinelearning.streamlit.app/)
