# 💳 Credit Card Fraud Detection

## 📌 About the Project  
This project focuses on detecting fraudulent credit card transactions using Logistic Regression.  
Since the dataset is highly imbalanced, an under-sampling technique is applied to balance normal and fraudulent transactions before training the model.

---

## 📁 Dataset  
- File: credit_data.csv  
- Target Column: Class  
  - 0 → Normal Transaction  
  - 1 → Fraudulent Transaction  
- The dataset contains a very large number of normal transactions and very few fraudulent ones.

---

## 🛠 Tech Stack  
- Python  
- NumPy  
- Pandas  
- Scikit-learn  

---

## 🔄 Project Workflow  

### 1. Import Libraries  
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
```

### 2. Load Dataset  
```python
credit_card_data = pd.read_csv('credit_data.csv')
```

### 3. Data Exploration  
- View first and last rows  
- Check dataset info  
- Check missing values  
- Check class distribution  

### 4. Handle Class Imbalance  
- Separate normal and fraud transactions  
- Randomly sample 492 normal transactions  
- Combine with all fraud transactions  

```python
legit_sample = legit.sample(n=492)
new_dataset = pd.concat([legit_sample, fraud], axis=0)
```

### 5. Feature & Target Split  
```python
X = new_dataset.drop(columns='Class', axis=1)
Y = new_dataset['Class']
```

### 6. Train-Test Split  
```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)
```

### 7. Train Model  
```python
model = LogisticRegression()
model.fit(X_train, Y_train)
```

### 8. Evaluate Model  
```python
training_accuracy = accuracy_score(model.predict(X_train), Y_train)
testing_accuracy = accuracy_score(model.predict(X_test), Y_test)
```

---

## 📊 Results  
- Accuracy is calculated for both training and testing data.  
- Under-sampling improves the model’s ability to detect fraud.

---

## 🚀 How to Run  

1. Clone the repository  
2. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn
   ```
3. Place credit_data.csv in the project folder  
4. Run the Python file or Jupyter Notebook  

---

## 📈 Future Scope  
- Use SMOTE or over-sampling  
- Try advanced models like Random Forest, XGBoost  
- Evaluate using precision, recall, F1-score, ROC-AUC  

---

## ✅ Conclusion  
This project shows that Logistic Regression can effectively detect fraudulent transactions when class imbalance is handled properly using under-sampling.
