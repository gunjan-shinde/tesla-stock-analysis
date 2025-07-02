import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn import metrics

import warnings

warnings.filterwarnings("ignore")

# Load the dataset
df = pd.read_csv(r"C:\Users\Gunjan\Downloads\Tesla.csv")

# Preview the dataset
print("Initial Data Preview:")
print(df.head())

# Basic info
print("\nDataset shape:", df.shape)
print("\nStatistical Description:\n", df.describe())
print("\nInfo:")
df.info()

# Plot the closing prices
plt.figure(figsize=(15, 5))
plt.plot(df["Close"], label="Close Price")
plt.title("Tesla Close Price Over Time")
plt.xlabel("Index")
plt.ylabel("Price in Dollars")
plt.grid(True)
plt.legend()
plt.show()

# Drop 'Adj Close' if it exists
if "Adj Close" in df.columns:
    df = df.drop(["Adj Close"], axis=1)
    print("\nDropped 'Adj Close' column.")
else:
    print("\n'Adj Close' column not found. Skipping drop.")

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Feature distribution
features = ["Open", "High", "Low", "Close", "Volume"]
plt.figure(figsize=(20, 10))
for i, col in enumerate(features):
    plt.subplot(2, 3, i + 1)
    sb.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
plt.tight_layout()
plt.show()

# Box plots
plt.figure(figsize=(20, 10))
for i, col in enumerate(features):
    plt.subplot(2, 3, i + 1)
    sb.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
plt.tight_layout()
plt.show()

# Convert 'Date' to datetime and extract new features
df["Date"] = pd.to_datetime(df["Date"])
df["day"] = df["Date"].dt.day

df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year
df["is_quarter_end"] = np.where(df["month"] % 3 == 0, 1, 0)

# Final data preview
print("\nWith new time-based features added:")
print(df.head())

# Year-wise average price plots
data_grouped = df.drop("Date", axis=1).groupby("year").mean()
plt.figure(figsize=(20, 10))
for i, col in enumerate(["Open", "High", "Low", "Close"]):
    plt.subplot(2, 2, i + 1)
    data_grouped[col].plot.bar()
    plt.title(f"Average {col} Price per Year")
    plt.ylabel("Price")
    plt.xlabel("Year")
plt.tight_layout()
plt.show()

# Create new features
df["open-close"] = df["Open"] - df["Close"]
df["low-high"] = df["Low"] - df["High"]
df["target"] = np.where(df["Close"].shift(-1) > df["Close"], 1, 0)

# Target class distribution
plt.figure()
plt.pie(df["target"].value_counts(), labels=[0, 1], autopct="%1.1f%%")
plt.title("Target Class Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 10))
sb.heatmap(df.drop("Date", axis=1).corr() > 0.9, annot=True, cbar=False)
plt.title("High Correlation Features (Corr > 0.9)")
plt.show()

# Feature selection
features = df[["open-close", "low-high", "is_quarter_end"]]
target = df["target"]

# Feature scaling
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Train-test split
X_train, X_valid, Y_train, Y_valid = train_test_split(
    features_scaled, target, test_size=0.1, random_state=2022
)

print("\nTrain and Validation set shapes:")
print("X_train:", X_train.shape)
print("X_valid:", X_valid.shape)
