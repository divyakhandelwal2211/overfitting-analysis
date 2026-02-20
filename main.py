# main.py

from src.preprocess import preprocess_data
from src.model_training import train_model
from src.evaluate import evaluate_model

def main():

    file_path = "data/realistic_800_samples_120_features.csv"

    # Preprocess (loads internally)
    X_train, X_test, y_train, y_test = preprocess_data(file_path)

    # Train Model (L1 Regularization)
    model = train_model(X_train, y_train)

    # Evaluate
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()