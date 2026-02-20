# 🧠 High-Dimensional Classification with L1 Regularization

## 📌 Project Overview

This project demonstrates how to handle **high-dimensional data (120 features, 800 samples)** while preventing overfitting using **L1 Regularized Logistic Regression**.

High-dimensional datasets often lead to model overfitting due to increased complexity. This project applies embedded feature selection through L1 regularization to improve generalization performance.

---

## 🚀 Problem Statement

Given:
- 800 samples
- 120 features

The goal was to:
- Build a binary classification model
- Prevent overfitting
- Ensure good generalization on unseen data

Since the number of features is relatively high compared to the number of samples, the dataset poses a **High Dimensional Low Sample Size (HDLSS)** challenge.

---

## 🎯 Solution Approach

### 1️⃣ Data Preprocessing
- Standard Scaling
- Stratified Train-Test Split

### 2️⃣ Model Selection
- Logistic Regression
- L1 Regularization (Embedded Feature Selection)

### 3️⃣ Why L1 Regularization?

L1 minimizes:

Loss = LogLoss + λ Σ |w|

It:
- Shrinks irrelevant feature weights to zero
- Performs automatic feature selection
- Reduces model complexity
- Prevents overfitting

### 4️⃣ Solver Used
- `liblinear`
- Required for L1 penalty
- Efficient for small-to-medium datasets

### 5️⃣ Convergence Handling
- `max_iter=1000` used to ensure proper convergence

---

## 📊 Model Performance

- High accuracy with strong generalization
- Similar train and test accuracy
- Reduced feature influence via sparsity

---
💡 Key Learnings

Importance of regularization in high-dimensional datasets

Difference between L1 and L2 regularization

How L1 performs embedded feature selection

Role of solvers in optimization

Preventing overfitting through model complexity control
