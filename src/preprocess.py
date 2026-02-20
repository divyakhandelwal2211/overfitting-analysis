# src/preprocess.py

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# Import load_data function
from src.data_load import load_data


def preprocess_data(file_path: str, target_column: str = None):
    """
    Load and preprocess dataset.

    Parameters:
    ----------
    file_path : str
        Path to dataset CSV file.
    target_column : str (optional)
        Name of target column if exists.

    Returns:
    -------
    X_train, X_test, y_train, y_test
    """

    # Load data using modular import
    df = load_data(file_path)

    # If target column is provided
    if target_column:
        X = df.drop(columns=[target_column])
        y = df[target_column]

    else:
        # If no target column, create dummy binary target
        X = df.copy()
        y = (df.iloc[:, 0] > 0).astype(int)

    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Preprocessing completed.")
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_test, y_train, y_test