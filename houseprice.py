import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np

file_path = "housing.csv"
data = pd.read_csv(file_path)

data["total_bedrooms"] = data["total_bedrooms"].fillna(data["total_bedrooms"].median())

data["ocean_proximity"] = LabelEncoder().fit_transform(data["ocean_proximity"])

X = data.drop("median_house_value", axis=1)
y = data["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

reg_model = LinearRegression()
reg_model.fit(X_train_scaled, y_train)

y_pred_reg = reg_model.predict(X_test_scaled)

print("Regression Results:")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_reg)))
print("MAE:", mean_absolute_error(y_test, y_pred_reg))
print("R²:", r2_score(y_test, y_pred_reg))

median_value = data["median_house_value"].median()
y_class = (y > median_value).astype(int)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2, random_state=42)

X_train_c_scaled = scaler.fit_transform(X_train_c)
X_test_c_scaled = scaler.transform(X_test_c)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_c_scaled, y_train_c)

y_pred_class = clf.predict(X_test_c_scaled)

print("\nClassification Results:")
print("Accuracy:", accuracy_score(y_test_c, y_pred_class))
print("Precision:", precision_score(y_test_c, y_pred_class))
print("F1 Score:", f1_score(y_test_c, y_pred_class))
print("\nClassification Report:\n", classification_report(y_test_c, y_pred_class))
