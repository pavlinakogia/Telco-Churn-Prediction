from src.preprocessing import load_and_split_data, apply_preprocessing
from src.train_classical import train_classical_with_tuning
from src.train_neural import train_neural_network
from src.evaluate import evaluate_classical, evaluate_neural, compare_models, run_pca_exploration, \
    plot_feature_importance
from sklearn.metrics import roc_curve, auc
import joblib
import shutil
import os
import pandas as pd


def main():
    dataset_path = 'data/dataset.csv'

    # STEP 1: Split
    print("\n" + "=" * 30)
    print("Step 1: Splitting data...")
    train_df, val_df, test_df = load_and_split_data(dataset_path)

    # STEP 2: Preprocessing
    print("\nStep 2: Applying Preprocessing...")
    X_train, y_train, X_val, y_val, X_test, y_test = apply_preprocessing(train_df, val_df, test_df)

    feature_cols = train_df.drop(['Churn', 'customerID'], axis=1, errors='ignore').columns

    # PCA
    run_pca_exploration(X_train, y_train)

    # STEP 3.1: Training Tuned Random Forest
    print("\nStep 3.1: Training Tuned Random Forest...")
    model_cl = train_classical_with_tuning(X_train, y_train)

    # --- FEATURE IMPORTANCE ---
    dummy_df = pd.get_dummies(train_df.drop(['Churn', 'customerID'], axis=1), drop_first=True)
    plot_feature_importance(model_cl, dummy_df.columns)

    # STEP 3.2: Training Neural Network
    print("\nStep 3.2: Training Neural Network...")
    model_nn = train_neural_network(X_train, y_train, X_val, y_val)

    # STEP 4: Evaluation
    print("\n" + "=" * 30)
    print("Step 4: Evaluating & Comparing Models")
    probs_cl = evaluate_classical(model_cl, X_val, y_val, threshold=0.3)
    probs_nn = evaluate_neural(model_nn, X_val, y_val, threshold=0.3)
    compare_models(y_val, probs_cl, probs_nn)

    # STEP 5: Winner Selection
    auc_cl = auc(*roc_curve(y_val, probs_cl)[:2])
    auc_nn = auc(*roc_curve(y_val, probs_nn)[:2])

    print("\n" + "=" * 30)
    if auc_cl > auc_nn:
        print(f"WINNER: Random Forest (AUC: {auc_cl:.4f})")
        shutil.copy('models/classical_model.pkl', 'models/best_model.pkl')
    else:
        print(f"WINNER: Neural Network (AUC: {auc_nn:.4f})")
        joblib.dump(model_nn, 'models/best_model.pkl')

    print("The best model has been saved as 'models/best_model.pkl'")
    print("=" * 30)
    print("Project Pipeline Finished Successfully!")


if __name__ == "__main__":
    main()
