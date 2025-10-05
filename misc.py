import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# Data Loading function
def load_data():
    """Loads the Boston Housing dataset manually."""
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None) 
    
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    
    feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
                     'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
                     
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target 
    return df

# Data Preprocessing function
def preprocess_data(df, target_column='MEDV', test_size=0.2, random_state=42):
    """Splits data into features (X) and target (y), then into training/testing sets."""
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test

# Model Training function
def train_model(model, X_train, y_train):
    """Trains the given scikit-learn model."""
    print(f"Training model: {type(model).__name__}")
    model.fit(X_train, y_train)
    return model

# Model Evaluation function
def evaluate_model(model, X_test, y_test):
    """Evaluates the model and returns the Mean Squared Error (MSE)."""
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"Model {type(model).__name__} MSE: {mse:.4f}")
    return mse