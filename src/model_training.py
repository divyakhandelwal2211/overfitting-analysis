# src/model_training.py

from sklearn.linear_model import LogisticRegression
import numpy as np

def train_model(X_train, y_train):

    model = LogisticRegression(
        penalty='l1',
        solver='liblinear',   # Required for L1
        C=1.0,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    # Count how many features became zero
    zero_coeff = np.sum(model.coef_ == 0)
    total_coeff = model.coef_.size

    print(f"Total Features: {total_coeff}")
    print(f"Zero Coefficients (removed features): {zero_coeff}")

    return model