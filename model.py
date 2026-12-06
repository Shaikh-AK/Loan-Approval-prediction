import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("Loan_500.csv")

# Features include requested loan amount
X = df[
    [
        "Person_Age",
        "Income",
        "Education",
        "Gender",
        "Employment_Experience",
        "Home_Ownership",
        "Loan_Amount"
    ]
]

# Target
y = df["Loan_Approved"]

numeric_columns = [
    "Person_Age",
    "Income",
    "Employment_Experience",
    "Loan_Amount"
]

categorical_columns = [
    "Education",
    "Gender",
    "Home_Ownership"
]

preprocessor = ColumnTransformer([
    ("numbers", "passthrough", numeric_columns),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model trained successfully!")
print("Test accuracy:", round(accuracy * 100, 2), "%")


def predict_loan(age, income, education, gender, experience, ownership, loan_amount):
    new_applicant = pd.DataFrame([{
        "Person_Age": age,
        "Income": income,
        "Education": education,
        "Gender": gender,
        "Employment_Experience": experience,
        "Home_Ownership": ownership,
        "Loan_Amount": loan_amount
    }])

    return model.predict(new_applicant)[0]
