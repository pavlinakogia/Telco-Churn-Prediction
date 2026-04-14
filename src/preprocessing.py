import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_split_data(file_path):
    df = pd.read_csv(file_path)

    # Βασικό καθάρισμα TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)

    # Split 80/10/10
    train_val, test = train_test_split(df, test_size=0.1, random_state=42, stratify=df['Churn'])
    train, val = train_test_split(train_val, test_size=0.111, random_state=42, stratify=train_val['Churn'])

    return train, val, test


def apply_preprocessing(train, val, test):

    # 1. Feature Engineering
    for df in [train, val, test]:
        services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                    'StreamingMovies']
        df['TotalServices'] = (df[services] == 'Yes').sum(axis=1)
        df['AvgCostPerService'] = df['MonthlyCharges'] / (df['TotalServices'] + 1)

    # 2. One-Hot Encoding
    cat_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                'PaperlessBilling', 'PaymentMethod']

    train_encoded = pd.get_dummies(train, columns=cat_cols, drop_first=True)
    val_encoded = pd.get_dummies(val, columns=cat_cols, drop_first=True)
    test_encoded = pd.get_dummies(test, columns=cat_cols, drop_first=True)

    # Ευθυγράμμιση στηλών
    train_encoded, val_encoded = train_encoded.align(val_encoded, join='left', axis=1, fill_value=0)
    train_encoded, test_encoded = train_encoded.align(test_encoded, join='left', axis=1, fill_value=0)

    # Προετοιμασία Target και Features
    target_map = {'Yes': 1, 'No': 0}
    y_train = train_encoded['Churn'].map(target_map)
    y_val = val_encoded['Churn'].map(target_map)
    y_test = test_encoded['Churn'].map(target_map)

    X_train = train_encoded.drop(['Churn', 'customerID'], axis=1)
    X_val = val_encoded.drop(['Churn', 'customerID'], axis=1)
    X_test = test_encoded.drop(['Churn', 'customerID'], axis=1)

    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Αποθήκευση Scaler
    joblib.dump(scaler, 'models/scaler.pkl')

    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test