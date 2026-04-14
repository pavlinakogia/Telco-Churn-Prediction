import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score


def train_classical_with_tuning(X_train, y_train):
    """
    Εκπαιδεύει έναν Random Forest Classifier χρησιμοποιώντας GridSearchCV
    για την εύρεση των βέλτιστων υπερπαραμέτρων.
    """
    print("\n--- Running Hyperparameter Tuning (Grid Search) ---")

    # Ορίζουμε τις επιλογές που θα δοκιμάσουμε
    param_grid = {
        'n_estimators': [100, 200],  # Αριθμός δέντρων στο δάσος
        'max_depth': [10, 20, None],  # Μέγιστο βάθος κάθε δέντρου
        'min_samples_split': [2, 5, 10],  # Ελάχιστα δείγματα για να δημιουργηθεί ένας κλάδος
        'class_weight': ['balanced']  # Διαχείριση της ανισορροπίας (Churn vs No Churn)
    }

    # Δημιουργούμε το βασικό μοντέλο
    rf = RandomForestClassifier(random_state=42)

    # cv=3: Χωρίζει τα δεδομένα σε 3 κομμάτια για εσωτερική επαλήθευση
    # n_jobs=-1: Χρησιμοποιεί όλους τους πυρήνες
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\n--- Tuning Results ---")
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation AUC: {grid_search.best_score_:.4f}")

    # Κρατάμε το καλύτερο μοντέλο που βρέθηκε
    best_model = grid_search.best_estimator_

    # Αποθηκεύουμε το μοντέλο
    joblib.dump(best_model, 'models/classical_model.pkl')
    print("Tuned Random Forest saved in models/classical_model.pkl")

    return best_model
