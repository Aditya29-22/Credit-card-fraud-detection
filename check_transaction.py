import joblib
import pandas as pd
import numpy as np
import os

def check_transaction(Time=None, Amount=None, V_features=None):
    """
    Check if a credit card transaction is fraudulent.
    
    Parameters:
    - Time: Time in seconds elapsed between each transaction and the first transaction
    - Amount: Transaction amount
    - V_features: Dictionary of V1-V28 features (optional). If not provided, will use dataset averages.
    
    Returns:
    - prediction: 0 (Normal) or 1 (Fraud)
    - probability: Probability of fraud (0-1)
    - risk_level: 'Low', 'Medium', or 'High'
    """
    
    # Load model and scaler
    if not os.path.exists('fraud_detection_model.pkl') or not os.path.exists('scaler.pkl'):
        print("Error: Model files not found. Please run credit_card_fraud_detection.py first.")
        return None, None, None
    
    model = joblib.load('fraud_detection_model.pkl')
    scaler = joblib.load('scaler.pkl')
    
    # Load dataset to get feature statistics for V features
    import kagglehub
    path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    dataset_path = os.path.join(path, "creditcard.csv")
    df = pd.read_csv(dataset_path)
    
    # Prepare feature vector
    feature_names = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
                     'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
                     'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']
    
    features = {}
    
    # Set Time (default to 0 if not provided)
    features['Time'] = Time if Time is not None else 0.0
    
    # Set Amount (required)
    if Amount is None:
        print("Error: Transaction Amount is required.")
        return None, None, None
    features['Amount'] = Amount
    
    # Set V features
    if V_features is None:
        # Use mean values from normal transactions as default
        normal_df = df[df['Class'] == 0]
        for i in range(1, 29):
            v_name = f'V{i}'
            features[v_name] = normal_df[v_name].mean()
    else:
        # Use provided V features
        for i in range(1, 29):
            v_name = f'V{i}'
            features[v_name] = V_features.get(v_name, df[v_name].mean())
    
    # Create DataFrame with correct column order
    transaction_df = pd.DataFrame([features])[feature_names]
    
    # Scale features
    transaction_scaled = scaler.transform(transaction_df)
    
    # Make prediction
    prediction = model.predict(transaction_scaled)[0]
    probability = model.predict_proba(transaction_scaled)[0][1]
    
    # Determine risk level
    if probability < 0.3:
        risk_level = 'Low'
    elif probability < 0.7:
        risk_level = 'Medium'
    else:
        risk_level = 'High'
    
    return prediction, probability, risk_level


def interactive_check():
    """Interactive function to check a transaction."""
    print("\n" + "="*60)
    print("CREDIT CARD FRAUD DETECTION - TRANSACTION CHECKER")
    print("="*60)
    
    try:
        # Get transaction details
        print("\nEnter transaction details:")
        time_input = input("Time (seconds since first transaction, or press Enter for 0): ").strip()
        Time = float(time_input) if time_input else 0.0
        
        amount_input = input("Transaction Amount ($): ").strip()
        if not amount_input:
            print("Error: Amount is required!")
            return
        Amount = float(amount_input)
        
        print("\nNote: V1-V28 features (PCA components) will use dataset averages.")
        print("For more accurate results, provide all features from your transaction data.")
        
        use_custom = input("\nDo you have V1-V28 features? (y/n): ").strip().lower()
        V_features = None
        
        if use_custom == 'y':
            V_features = {}
            print("\nEnter V features (or press Enter to use default):")
            for i in range(1, 29):
                v_input = input(f"V{i}: ").strip()
                if v_input:
                    try:
                        V_features[f'V{i}'] = float(v_input)
                    except ValueError:
                        print(f"Invalid input for V{i}, using default.")
        
        # Check transaction
        print("\nAnalyzing transaction...")
        prediction, probability, risk_level = check_transaction(Time, Amount, V_features)
        
        if prediction is not None:
            print("\n" + "="*60)
            print("RESULT")
            print("="*60)
            print(f"Transaction Amount: ${Amount:,.2f}")
            print(f"Time: {Time} seconds")
            print(f"\nPrediction: {'⚠️  FRAUD DETECTED' if prediction == 1 else '✅ NORMAL TRANSACTION'}")
            print(f"Fraud Probability: {probability*100:.2f}%")
            print(f"Risk Level: {risk_level}")
            
            if prediction == 1:
                print("\n⚠️  WARNING: This transaction has been flagged as potentially fraudulent!")
                print("Please review this transaction carefully.")
            else:
                print("\n✅ This transaction appears to be normal.")
            
            print("="*60)
        
    except ValueError as e:
        print(f"Error: Invalid input. Please enter numeric values. {e}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    interactive_check()

