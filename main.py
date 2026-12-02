
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# STAGE 1: LOAD AND EXPLORE DATASET
# ==========================================

DATA_PATH = Path("data/titanic.csv")
CLEANED_DATA_PATH = Path("data/cleaned_titanic.csv")
CHARTS_DIR = Path("charts")

CHARTS_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Place titanic.csv inside the data folder."
    )

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("\nFirst 5 rows:\n", df.head())
print("\nLast 5 rows:\n", df.tail())
print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nStatistical summary:\n", df.describe(include="all"))
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

required_columns = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex",
    "Age", "SibSp", "Parch", "Ticket", "Fare",
    "Cabin", "Embarked"
]

missing_columns = [
    column for column in required_columns if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# ==========================================
# STAGE 2: DATA CLEANING
# ==========================================

df_clean = df.copy()

df_clean = df_clean.drop_duplicates(subset=["PassengerId"])

df_clean["Age"] = df_clean.groupby(
    ["Pclass", "Sex"]
)["Age"].transform(lambda values: values.fillna(values.median()))

df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median())

df_clean["Embarked"] = df_clean["Embarked"].fillna(
    df_clean["Embarked"].mode()[0]
)

df_clean["Cabin"] = df_clean["Cabin"].fillna("Unknown")

df_clean["Fare"] = df_clean.groupby(
    "Pclass"
)["Fare"].transform(lambda values: values.fillna(values.median()))

df_clean["Fare"] = df_clean["Fare"].fillna(df_clean["Fare"].median())

print("\n========== DATA CLEANING ==========")
print("\nMissing values after cleaning:\n", df_clean.isnull().sum())
print("\nCleaned dataset shape:", df_clean.shape)

df_clean.to_csv(CLEANED_DATA_PATH, index=False)
print("\nCleaned dataset saved to:", CLEANED_DATA_PATH)

# ==========================================
# STAGE 3: DATA ANALYSIS
# ==========================================

print("\n========== DATA ANALYSIS ==========")

survival_count = df_clean["Survived"].value_counts().sort_index()
survival_rate = df_clean["Survived"].mean() * 100

print("\nSurvival count:\n", survival_count)
print(f"\nOverall survival rate: {survival_rate:.2f}%")

print("\nGender-wise survival rate:\n",
      df_clean.groupby("Sex")["Survived"].mean() * 100)

print("\nPassenger class-wise survival rate:\n",
      df_clean.groupby("Pclass")["Survived"].mean() * 100)

print("\nAge statistics:\n", df_clean["Age"].describe())

df_clean["AgeGroup"] = pd.cut(
    df_clean["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Adult", "Middle Aged", "Senior"],
    include_lowest=True
)

print("\nAge group-wise survival rate:\n",
      df_clean.groupby("AgeGroup", observed=False)["Survived"].mean() * 100)

print("\nAverage fare by passenger class:\n",
      df_clean.groupby("Pclass")["Fare"].mean())

df_clean["FamilySize"] = df_clean["SibSp"] + df_clean["Parch"] + 1

print("\nFamily size survival rate:\n",
      df_clean.groupby("FamilySize")["Survived"].mean() * 100)

print("\nCorrelation matrix:\n",
      df_clean.select_dtypes(include="number").corr())

print("\n========== KEY INSIGHTS ==========")

gender_survival = df_clean.groupby("Sex")["Survived"].mean() * 100
class_survival = df_clean.groupby("Pclass")["Survived"].mean() * 100

print(f"Overall survival rate: {survival_rate:.2f}%")
print(f"Female survival rate: {gender_survival.get('female', 0):.2f}%")
print(f"Male survival rate: {gender_survival.get('male', 0):.2f}%")
print(f"First-class survival rate: {class_survival.get(1, 0):.2f}%")
print(f"Second-class survival rate: {class_survival.get(2, 0):.2f}%")
print(f"Third-class survival rate: {class_survival.get(3, 0):.2f}%")

# ==========================================
# STAGE 4: DATA VISUALIZATION
# ==========================================

sns.set_theme(style="whitegrid")

# Chart 1: Survival Count
plt.figure(figsize=(7, 5))
sns.countplot(data=df_clean, x="Survived")
plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survival (0 = Not Survived, 1 = Survived)")
plt.ylabel("Number of Passengers")
plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.tight_layout()
plt.savefig(CHARTS_DIR / "01_survival_count.png", dpi=300)
plt.close()

# Chart 2: Survival Percentage
plt.figure(figsize=(7, 5))
survival_labels = ["Not Survived", "Survived"]
plt.pie(
    survival_count.values,
    labels=survival_labels,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Titanic Survival Percentage")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "02_survival_percentage.png", dpi=300)
plt.close()

# Chart 3: Gender-wise Survival
plt.figure(figsize=(7, 5))
sns.barplot(data=df_clean, x="Sex", y="Survived", errorbar=None)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "03_gender_survival.png", dpi=300)
plt.close()

# Chart 4: Passenger Class Survival
plt.figure(figsize=(7, 5))
sns.barplot(data=df_clean, x="Pclass", y="Survived", errorbar=None)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "04_class_survival.png", dpi=300)
plt.close()

# Chart 5: Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df_clean, x="Age", bins=25, kde=True)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "05_age_distribution.png", dpi=300)
plt.close()

# Chart 6: Fare Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df_clean, x="Fare", bins=30, kde=True)
plt.title("Fare Distribution of Titanic Passengers")
plt.xlabel("Ticket Fare")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "06_fare_distribution.png", dpi=300)
plt.close()

# Chart 7: Correlation Heatmap
plt.figure(figsize=(10, 7))
correlation = df_clean.select_dtypes(include="number").corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Titanic Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "07_correlation_heatmap.png", dpi=300)
plt.close()

print("\n========== VISUALIZATION COMPLETED ==========")
print("All 7 charts saved inside the charts folder.")

print("\nProject analysis completed successfully!")
