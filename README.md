#  Telco Customer Churn Prediction: End-to-End ML Pipeline

##  Project Objective
This project aims to predict customer churn for a telecommunications company. By identifying customers likely to leave, the business can implement targeted retention strategies. This project demonstrates a complete Data Science workflow, comparing **Classical Machine Learning (Tuned Random Forest)** with **Deep Learning (PyTorch)**.

---

##  Key Achievements
- **Model Winner:** Hyperparameter-Tuned Random Forest (AUC: 0.84).
- **Optimization:** Achieved an **88% Recall** for the Churn class by implementing Threshold Moving (0.3), prioritizing the detection of potential leavers.
- **Deep Learning:** Implemented a PyTorch Neural Network with Early Stopping and Dropout for robust performance.

---

##  Tech Stack & Libraries
- **Language:** Python 3.14
- **Data Handling:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (Random Forest, PCA, GridSearchCV)
- **Deep Learning:** PyTorch
- **Visualizations:** Matplotlib, Seaborn
- **Model Persistence:** Joblib

---

##  Methodology & Pipeline Steps

### 1. Data Preprocessing & Feature Engineering
- **Feature Creation:** Developed `TotalServices` and `AvgCostPerService` to quantify customer value.
- **Categorical Encoding:** Applied **One-Hot Encoding** to 15 variables, expanding the feature set to 32 dimensions.
- **Scaling:** Utilized `StandardScaler` to normalize features for the Neural Network.

### 2. Exploratory PCA (Dimensionality Reduction)
- Performed **Principal Component Analysis** to visualize high-dimensional data in 2D.
- **Insight:** The PCA plot showed significant overlap between classes, indicating a complex, non-linear classification problem.

### 3. Model Development & Tuning
- **Classical ML:** Conducted a **GridSearchCV** with 54 fits to optimize the Random Forest (Best params: `max_depth: 10`, `n_estimators: 200`, `class_weight: 'balanced'`).
- **Deep Learning:** Built a Neural Network with 2 hidden layers (ReLU) and a Sigmoid output. Applied **Early Stopping** (at epoch 23) to prevent overfitting.

### 4. Evaluation & Comparison
We compared models based on **ROC-AUC** and **Recall** (Sensitivity).
- **Threshold Moving:** Lowered the classification threshold to **0.3** to maximize Recall, ensuring the business captures 88% of churners.

---

##  Final Results & Insights

### Performance Metrics (at 0.3 Threshold)
| Metric | Tuned Random Forest | Neural Network |
| :--- | :--- | :--- |
| **ROC-AUC Score** | **0.8392** | 0.8400 |
| **Recall (Churn)** | **88%** | 68% |
| **Precision (Churn)** | 46% | 56% |

### Feature Importance 
The Random Forest model identified the following top predictors for churn:
1. **Tenure:** Newer customers are significantly more likely to churn.
2. **Contract Type (Month-to-month):** Customers without long-term commitments show higher volatility.
3. **Average Cost per Service:** High costs correlate strongly with customer departure.

---

##  Project Structure
```text
├── data/                   # Contains dataset.csv
├── models/                 # Saved .pkl and .pt models
├── src/
│   ├── preprocessing.py    # Data cleaning & engineering
│   ├── train_classical.py  # RF training with GridSearch
│   ├── train_neural.py     # PyTorch implementation
│   └── evaluate.py         # Plots (PCA, ROC, Confusion Matrix, Importance)
├── main.py                 # Pipeline Orchestrator
└── README.md               # Project Documentation
```

##  How to Run

Follow these steps to set up and execute the pipeline on your local machine.

### 1. Prerequisites
Ensure you have **Python 3.8 or higher** installed. You will need the following libraries:

```bash
pip install pandas numpy scikit-learn torch matplotlib seaborn joblib
```

2. Project Setup
Clone the repository to your local machine.

Create a folder named data in the root directory and place the dataset file (dataset.csv) inside it.

Create a folder named models in the root directory for saving outputs.

3. Execution
Run the entire pipeline (Preprocessing -> PCA -> Training -> Evaluation) with a single command:

 ```bash
python main.py
```

## Conclusion
The project concludes that Tuned Random Forest is the superior choice for this business case. While the Neural Network performed well, the Random Forest's ability to achieve high recall (88%) makes it a powerful tool for customer retention strategies.