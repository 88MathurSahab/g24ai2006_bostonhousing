from sklearn.kernel_ridge import KernelRidge
from misc import load_data, preprocess_data, train_model, evaluate_model

if __name__ == "__main__":
    print("--- Kernel Ridge Regressor Workflow ---")
    
    data_df = load_data()
    
    X_train, X_test, y_train, y_test = preprocess_data(data_df)
    
    kr_model = KernelRidge(alpha=1.0, kernel='rbf') 
    
    trained_kr_model = train_model(kr_model, X_train, y_train)
    
    avg_mse = evaluate_model(trained_kr_model, X_test, y_test)
    
    print(f"\nAverage MSE on test set for Kernel Ridge Regressor: {avg_mse:.4f}")