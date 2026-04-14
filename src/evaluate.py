import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.decomposition import PCA


def run_pca_exploration(X_train_scaled, y_train):
    print("\n--- Step 2.7: Running PCA Exploration ---")
    pca = PCA()
    pca_data = pca.fit_transform(X_train_scaled)

    # Scree Plot
    exp_var_cumul = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(8, 4))
    plt.bar(range(1, len(exp_var_cumul) + 1), pca.explained_variance_ratio_, alpha=0.5, label='Individual')
    plt.step(range(1, len(exp_var_cumul) + 1), exp_var_cumul, where='mid', label='Cumulative')
    plt.title('PCA - Scree Plot')
    plt.legend()
    plt.show()

    # 2D Projection
    plt.figure(figsize=(10, 6))
    plt.scatter(pca_data[y_train == 0, 0], pca_data[y_train == 0, 1], label='Stayed', alpha=0.3, c='blue', s=10)
    plt.scatter(pca_data[y_train == 1, 0], pca_data[y_train == 1, 1], label='Churn', alpha=0.3, c='red', s=10)
    plt.title('PCA 2D Projection')
    plt.legend()
    plt.show()


def evaluate_classical(model, X_test, y_test, threshold=0.5):
    """Αξιολόγηση για το Random Forest."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    print(f"\n--- Random Forest Results (Threshold: {threshold}) ---")
    print(classification_report(y_test, preds))
    return probs


def evaluate_neural(model, X_test, y_test, threshold=0.5):
    """Αξιολόγηση για το Neural Network (PyTorch)."""
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(X_test_t)
        probs = outputs.numpy().flatten()
        preds = (probs >= threshold).astype(int)

    print(f"\n--- Neural Network Results (Threshold: {threshold}) ---")
    print(classification_report(y_test, preds))
    return probs


def compare_models(y_test, probs_cl, probs_nn):
    """Σύγκριση των δύο μοντέλων με ROC Curve."""
    fpr_cl, tpr_cl, _ = roc_curve(y_test, probs_cl)
    fpr_nn, tpr_nn, _ = roc_curve(y_test, probs_nn)

    plt.figure(figsize=(10, 6))
    plt.plot(fpr_cl, tpr_cl, label=f'Random Forest (AUC = {auc(fpr_cl, tpr_cl):.2f})')
    plt.plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {auc(fpr_nn, tpr_nn):.2f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.title('Model Comparison - ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.show()


def plot_feature_importance(model, feature_names):
    import pandas as pd
    import numpy as np

    importances = model.feature_importances_
    indices = np.argsort(importances)[-10:]  # Παίρνουμε τα top 10

    plt.figure(figsize=(10, 6))
    plt.title('Top 10 Important Features for Churn')
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.show()
