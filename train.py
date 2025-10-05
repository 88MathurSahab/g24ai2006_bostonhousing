from sklearn.tree import DecisionTreeRegressor
from misc import load_data, preprocess_data, train_model, evaluate_model

if __name__ == "__main__":
    print("--- Decision Tree Regressor Workflow ---")
    
    data_df = load_data()
    
    X_train, X_test, y_train, y_test = preprocess_data(data_df)
    
    dt_model = DecisionTreeRegressor(random_state=42)
    
    trained_dt_model = train_model(dt_model, X_train, y_train)
    
    avg_mse = evaluate_model(trained_dt_model, X_test, y_test)
    
    print(f"\nAverage MSE for Decision Tree Regressor: {avg_mse:.4f}") 