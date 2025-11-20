import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load dataset
df = pd.read_csv('loan_default.csv')

# Encode categorical columns
la = LabelEncoder()
categorical_columns = ['Gender', 'EmploymentStatus', 'MaritalStatus', 'Defaulted']
for column in categorical_columns:
    df[column] = la.fit_transform(df[column])

# Define features and target
X = df[['Gender', 'Age', 'Income', 'LoanAmount', 'LoanTerm',
        'CreditScore', 'EmploymentStatus', 'MaritalStatus', 'PreviousDefaults']]
y = df['Defaulted']

# Train model
dtc_model = DecisionTreeClassifier(random_state=65)
dtc_model.fit(X, y)

# Save trained model
with open("dtc_trained_model.pkl", "wb") as model_file:
    pickle.dump(dtc_model, model_file)

print("✅ Model trained and saved successfully as 'dtc_trained_model.pkl'")
