import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Load and clean dataset
data = pd.read_csv(r"D:\Datasets\Car_Tyres_Dataset.csv")
data.columns = data.columns.str.strip()
data = data.dropna(subset=['Rating'])

# Create target variable
data['Accident Risk'] = data['Rating'].apply(lambda x: 'High Risk' if x < 3 else 'Low Risk')

# Encode categorical features
label_encoders = {}
for column in ['Brand', 'Model', 'Submodel', 'Tyre Brand', 'Type', 'Size']:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# Convert Selling Price
data['Selling Price'] = data['Selling Price'].replace(',', '', regex=True).astype(float)

# Features & Target
X = data[['Brand', 'Model', 'Submodel', 'Tyre Brand', 'Type', 'Load Index', 'Size', 'Selling Price']]
risk_encoder = LabelEncoder()
y = risk_encoder.fit_transform(data['Accident Risk'])

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
logistic_model = LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced')
logistic_model.fit(X_train, y_train)

# Evaluate
y_pred = logistic_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=risk_encoder.classes_)

print(f"🎯 Accident Prediction Model Results:")
print(f"Accuracy: {accuracy:.2f}")
print(f"\nClassification Report:\n{report}")

# Sample prediction
sample_data = pd.DataFrame({
    'Brand': [0], 'Model': [0], 'Submodel': [0], 'Tyre Brand': [0],
    'Type': [0], 'Load Index': [5], 'Size': [0], 'Selling Price': [25000]
})
sample_scaled = scaler.transform(sample_data)
sample_pred = logistic_model.predict(sample_scaled)
sample_probs = logistic_model.predict_proba(sample_scaled)[0]

print(f"\n📊 Sample Prediction:")
print(f"Risk Level: {risk_encoder.inverse_transform(sample_pred)[0]}")
print(f"Probabilities: High Risk={sample_probs[0]:.2f}, Low Risk={sample_probs[1]:.2f}")
