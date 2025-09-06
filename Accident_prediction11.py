


import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# 1. Load and clean dataset
# ------------------------------
data = pd.read_csv(r"D:\Datasets\Car_Tyres_Dataset.csv")

# Clean column names (remove spaces)
data.columns = data.columns.str.strip()

# Drop rows without rating
data = data.dropna(subset=['Rating'])

# Create target variable Accident Risk
data['Accident Risk'] = data['Rating'].apply(lambda x: 'High Risk' if x < 3 else 'Low Risk')

# ------------------------------
# 2. Encode categorical features
# ------------------------------
label_encoders = {}
for column in ['Brand', 'Model', 'Submodel', 'Tyre Brand', 'Type', 'Size']:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# Convert Selling Price into float (remove commas)
data['Selling Price'] = data['Selling Price'].replace(',', '', regex=True).astype(float)

# ------------------------------
# 3. Features & Target
# ------------------------------
X = data[['Brand', 'Model', 'Submodel', 'Tyre Brand', 'Type', 'Load Index', 'Size', 'Selling Price']]

# Encode Accident Risk separately
risk_encoder = LabelEncoder()
y = risk_encoder.fit_transform(data['Accident Risk'])
# risk_encoder.classes_ will show ['High Risk', 'Low Risk']

# ------------------------------
# 4. Scale features
# ------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ------------------------------
# 5. Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 6. Train Logistic Regression with class balancing
# ------------------------------
logistic_model = LogisticRegression(
    random_state=42,
    max_iter=2000,
    class_weight='balanced'  # handles class imbalance
)
logistic_model.fit(X_train, y_train)

# ------------------------------
# 7. Model Evaluation
# ------------------------------
y_pred = logistic_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(
    y_test, y_pred, target_names=risk_encoder.classes_
)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", report)

# Check class distribution in training set
print("\nClass distribution in training data:")
print(pd.Series(y_train).value_counts())
print("\nRisk Encoder Classes:", risk_encoder.classes_)

# ------------------------------
# 8. User input for prediction
# ------------------------------
tire_brand = input("Enter Tire Brand: ")
tire_type = input("Enter Tire Type (e.g., Tubeless): ")
load_index = int(input("Enter Load Index: "))
size = input("Enter Tire Size: ")
selling_price = float(input("Enter Selling Price: "))

# Safe encoder function
def safe_encode(value, encoder):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        return 0  # fallback if unseen

# Prepare user input data
user_data = pd.DataFrame({
    'Brand': [safe_encode(tire_brand, label_encoders['Brand'])],
    'Model': [0],  # placeholder
    'Submodel': [0],  # placeholder
    'Tyre Brand': [safe_encode(tire_brand, label_encoders['Tyre Brand'])],
    'Type': [safe_encode(tire_type, label_encoders['Type'])],
    'Load Index': [load_index],
    'Size': [safe_encode(size, label_encoders['Size'])],
    'Selling Price': [selling_price]
})

# Scale user data
user_data_scaled = scaler.transform(user_data)

# Predict with probabilities
probs = logistic_model.predict_proba(user_data_scaled)[0]
user_prediction = logistic_model.predict(user_data_scaled)
risk_level = risk_encoder.inverse_transform(user_prediction)[0]

print(f"\nBased on your input, the vehicle is predicted to be at: {risk_level}")
print(f"Prediction Probabilities: High Risk={probs[0]:.2f}, Low Risk={probs[1]:.2f}")


# In[ ]:




