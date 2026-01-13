# Predictive Maintenance of Industrial Machines Using ML

This project uses the **AI4I 2020 Predictive Maintenance dataset** to predict machine failures using various Machine Learning models. The workflow includes preprocessing, model training, evaluation, hyperparameter tuning, and visualization.

## Dataset
- Source: [AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/andrewmvd/ai4i-2020-predictive-maintenance-dataset)
- Size: 10,000+ records
- Features: Sensor readings (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`), and machine failure indicator (`Machine failure`).

## Methodology
1. **Data Preprocessing**
   - Handling missing values with `SimpleImputer`.
   - Scaling numeric features with `StandardScaler`.
   - Encoding categorical features with `OneHotEncoder`.

2. **Baseline Models**
   - Logistic Regression
   - KNN
   - Decision Tree
   - Random Forest
   - Gradient Boosting
   - AdaBoost
   - Bagging
   - SVM
   - XGBoost
   - Naive Bayes

3. **Evaluation Metrics**
   - Accuracy, Precision, Recall, F1 Score
   - Confusion Matrix
   - ROC-AUC Curve

4. **Hyperparameter Tuning**
   - Top models (Bagging, XGBoost, Gradient Boosting, Random Forest, Decision Tree) tuned using `RandomizedSearchCV` for optimized performance.

5. **Results**
   - Before and after tuning comparison.
   - Final evaluation on the best performing model with Confusion Matrix and ROC-AUC Curve.

## Key Insights
- **Best Model:** Bagging / XGBoost (depending on results)
- Hyperparameter tuning improved **F1 Score**, balancing precision and recall.
- This approach can help **prevent unexpected machine downtime**, saving costs in industrial operations.

## Usage
```python
# Load dataset
import pandas as pd
df = pd.read_csv("AI4I2020.csv")

# Preprocess, train models, evaluate
# Follow the pipeline provided in this repository
