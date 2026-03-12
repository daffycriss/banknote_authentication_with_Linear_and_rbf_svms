# Banknote Authentication with Linear and RBF SVMs

This repository contains a machine learning project that applies **Support Vector Machines (SVMs)** to the **Banknote Authentication dataset**. The goal is to classify banknotes as **genuine** or **counterfeit** using both **Linear** and **RBF** kernels, along with visualizations, hyperparameter tuning, and performance evaluation.

## Dataset

The Banknote Authentication dataset is available at [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/banknote+authentication).  
It contains 4 real-valued wavelet features extracted from banknote images and a binary label:

- **Features:** Variance (V1), Skewness (V2), Curtosis (V3), Entropy (V4)  
- **Label:** 0 = counterfeit, 1 = genuine  

For visualization and analysis, this project focuses on a 2D projection using **Variance (V1)** and **Curtosis (V3)**.

## Assignment Overview

1. **Load and Inspect Dataset**  
   - Load the dataset using `fetch_openml("banknote-authentication")` from `sklearn.datasets`.  
   - Select Variance (V1) and Curtosis (V3) as features for analysis.  
   - Perform exploratory data analysis: class distribution, mean, standard deviation, range, correlation, and missing values.

2. **Visualization**  
   - Create a scatter plot of Variance vs Curtosis, coloring points by class.  
   - Plot **Kernel Density Estimates (KDE)** for each class to highlight overlapping regions.  
   - Discuss whether the classes appear linearly separable.

3. **Linear SVMs**  
   - Standardize the two features.  
   - Train Linear SVM models with `C = 0.01` and `C = 1000`.  
   - Report number of support vectors and training F1-score.  
   - Plot decision boundaries, margins, and support vectors, discussing how C affects margin width, support vectors, and overfitting/underfitting.

4. **RBF SVM with Hyperparameter Tuning**  
   - Perform 5-fold cross-validation grid search for RBF SVM using:  
     - `C ∈ {0.1, 1, 10, 100}`  
     - `γ ∈ {0.1, 1, 10, 100}`  
   - Identify the best combination based on training F1-score.  
   - Report the number of support vectors, training F1-score, and plot decision boundaries.

5. **Train-Test Evaluation**  
   - Split dataset into training (80%) and test (20%) sets using stratified splitting.  
   - Train Linear SVC (`C=10`) and RBF SVC (best C from previous step).  
   - Evaluate both models on training and test sets using F1-score and classification reports.  
   - Discuss why RBF SVM may outperform linear SVM and compare separability in 2D vs higher dimensions.

## Requirements

- Python 3.x  
- Libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`  

## How to Run

1. Clone the repository:  
   ```bash
   git clone https://github.com/daffycriss/banknote_authentication_with_Linear_and_rbf_svms.git

2. Open the Jupyter Notebook:
   jupyter notebook Banknote_Authentication_SVM.ipynb

3. Follow the notebook to load data, preprocess features, train Linear and RBF SVMs, tune hyperparameters, visualize results, and evaluate performance.

## Outcome

This project demonstrates a complete SVM workflow including exploratory data analysis, visualization, model training, hyperparameter tuning, cross-validation, and performance evaluation for binary classification, applied to banknote authentication.
