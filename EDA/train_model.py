import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("="*70)
print("TRAINING AND SAVING MODEL FOR STREAMLIT DEPLOYMENT")
print("="*70)

print("\n1. Loading dataset")

df = pd.read_csv('scholarship_eligibility_dataset.csv')
print(f"Loaded {len(df)} records")

#Data Preprocessing
print("\n2. Preprocessing data")

# Drop student_id
df = df.drop('student_id', axis=1)

# Initialize label encoders
le_gender = LabelEncoder()
le_field = LabelEncoder()

# Encode categorical variables
df['gender'] = le_gender.fit_transform(df['gender'])
df['field_of_study'] = le_field.fit_transform(df['field_of_study'])

print("Encoded categorical variables")

# Separate features and target
X = df.drop('eligible', axis=1)
y = df['eligible']

# Save feature names
feature_names = X.columns.tolist()

print(f"Features: {len(feature_names)}")
print(f"Target distribution: {y.value_counts().to_dict()}")


print("\n3. Splitting data")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

#Scale Features
print("\n4. Scaling features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Applied StandardScaler")

#Training multiple models
print("\n5. Training multiple models...")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
    'SVM': SVC(probability=True, random_state=42)
}

results = []

for name, model in models.items():
    print(f"\n   Training {name}...")
    
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'Model_Object': model
    })
    
    print(f"Accuracy: {accuracy:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

#Select Best model
print("\n6. Selecting best model...")

results_df = pd.DataFrame(results)
best_idx = results_df['F1-Score'].idxmax()
best_model_name = results_df.loc[best_idx, 'Model']
best_model = results_df.loc[best_idx, 'Model_Object']
best_accuracy = results_df.loc[best_idx, 'Accuracy']
best_f1 = results_df.loc[best_idx, 'F1-Score']
best_roc_auc = results_df.loc[best_idx, 'ROC-AUC']

print(f"\n Best Model: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.4f}")
print(f"   F1-Score: {best_f1:.4f}")
print(f"   ROC-AUC: {best_roc_auc:.4f}")

# 7. SAVE ALL REQUIRED FILES
print("\n7. Saving model files...")

# Save best model
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("Saved: best_model.pkl")

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Saved: scaler.pkl")

# Save label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump({
        'gender': le_gender,
        'field_of_study': le_field
    }, f)
print("Saved: label_encoders.pkl")

# Save feature names
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("Saved: feature_names.pkl")

# Save metadata
metadata = {
    'best_model_name': best_model_name,
    'accuracy': best_accuracy,
    'f1_score': best_f1,
    'roc_auc': best_roc_auc,
    'feature_names': feature_names
}

with open('model_metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)
print("Saved: model_metadata.pkl")


print("\n8. Verifying saved files...")

import os

required_files = [
    'best_model.pkl',
    'scaler.pkl', 
    'label_encoders.pkl',
    'feature_names.pkl',
    'model_metadata.pkl'
]

all_exist = True
for file in required_files:
    exists = os.path.exists(file)
    status = "✓" if exists else "✗"
    print(f"{status} {file}")
    if not exists:
        all_exist = False


print("\n9. Testing model loading...")

try:
    with open('best_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        loaded_scaler = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        loaded_encoders = pickle.load(f)
    
    print("All files loaded successfully!")
    
    # Quick test prediction
    test_sample = X_test_scaled[0:1]
    test_pred = loaded_model.predict(test_sample)
    test_proba = loaded_model.predict_proba(test_sample)
    
    print(f"\nTest prediction: {test_pred[0]}")
    print(f"Test probability: {test_proba[0]}")
    
except Exception as e:
    print(f"Error loading files: {e}")
    all_exist = False

#Final Status
print("\n" + "="*70)
if all_exist:
    print("SUCCESS! ALL FILES CREATED AND VERIFIED")
    print("="*70)
    print("\nYou can now run your Streamlit app:")
    print("   streamlit run app.py")
else:
    print("ERROR! Some files are missing")
    print("="*70)
    print("\nPlease check the error messages above")

print("\n" + "="*70)
print("FILES CREATED:")
print("="*70)
for file in required_files:
    if os.path.exists(file):
        size = os.path.getsize(file)
        print(f"✓ {file:<30} ({size:,} bytes)")
print("="*70)