# credit-card-fraud-detection-eda
# 💳 Credit Card Fraud Detection – Exploratory Data Analysis (EDA)

##  Overview

Credit card fraud is a critical issue in the financial industry, causing significant financial losses every year. This project performs **Exploratory Data Analysis (EDA)** on real-world transaction data to identify patterns, anomalies, and key indicators of fraudulent behavior.

The goal is to understand how fraudulent transactions differ from legitimate ones using statistical analysis and visualizations.

---

##  Objectives

* Analyze transaction data to uncover patterns
* Identify differences between fraudulent and normal transactions
* Understand feature relationships using correlation analysis
* Detect anomalies through visualization techniques
* Provide insights for future fraud detection models

---

##  Dataset

* **Source:** Kaggle – Credit Card Fraud Detection Dataset
* **Records:** 284,807 transactions
* **Fraud Cases:** 492 (~0.17%)
* **Features:**

  * `Time` – Seconds elapsed between transactions
  * `Amount` – Transaction amount
  * `V1–V28` – PCA-transformed features
  * `Class` – Target variable (0 = Normal, 1 = Fraud)

---

##  Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Jupyter Notebook

---

##  Data Preprocessing

* Checked for missing values (none found)
* Normalized the `Amount` column
* Verified dataset imbalance
* Removed duplicate entries (if any)

---

##  Exploratory Data Analysis

### 1. Class Distribution

* Highly imbalanced dataset
* Fraud transactions are extremely rare

### 2. Transaction Amount Analysis

* Most transactions are of low value
* Fraudulent transactions show irregular patterns

### 3. Correlation Analysis

* Heatmap used to identify relationships between features
* Certain features show strong correlation with fraud

### 4. Outlier Detection

* Boxplots used to detect anomalies in transaction amounts

---

##  Visualizations

* Count Plot (Fraud vs Normal)
* Histogram (Transaction Amount Distribution)
* Correlation Heatmap
* Box Plot (Fraud vs Amount)

---

##  Key Insights

* Fraud transactions account for a very small percentage of total transactions
* Strong class imbalance makes fraud detection challenging
* Fraudulent transactions show unusual patterns in certain features
* Transaction amount alone is not sufficient to detect fraud

---

##  Conclusion

EDA helped uncover meaningful patterns and anomalies in the dataset. Fraudulent transactions differ significantly from normal transactions, but their rarity makes detection difficult. These insights can be used as a foundation for building machine learning models.

---

##  Future Scope

* Implement Machine Learning models (Logistic Regression, Random Forest)
* Use anomaly detection techniques
* Build real-time fraud detection systems
* Apply deep learning for improved accuracy

---

##  Project Structure

```
Credit-Card-Fraud-Detection/
│── data/
│   └── creditcard.csv
│── notebooks/
│   └── eda_analysis.ipynb
│── outputs/
│   └── visualizations/
│── README.md
```

---

##  How to Run

1. Clone the repository

```
git clone https://github.com/your-username/credit-card-fraud-eda.git
```

2. Install dependencies

```
pip install pandas numpy matplotlib seaborn
```

3. Run Jupyter Notebook

```
jupyter notebook
```

4. Open `eda_analysis.ipynb` and execute all cells

---

##  References

* Kaggle Dataset: https://www.kaggle.com/mlg-ulb/creditcardfraud
* Python Documentation
* Pandas & Seaborn Documentation

---

##  Author

**Arjith V**
AI & Data Science Student

---

##  Acknowledgment

This project is developed as part of an academic assignment to understand real-world applications of data analysis.
