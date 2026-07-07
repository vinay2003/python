import nbformat
import os

# Create a new notebook object
nb = nbformat.v4.new_notebook()

# Epic 1: Data Collection
md_epic1 = nbformat.v4.new_markdown_cell("""# Epic 1: Data Collection
## Story 1: Download the flood prediction dataset and load it into the Jupyter Notebook environment for analysis and model development.""")

code_epic1 = nbformat.v4.new_code_cell("""import pandas as pd
import numpy as np
import os

# Load dataset
df = pd.read_csv('data/flood_data.csv')
print("Dataset loaded successfully.")""")

# Epic 2: Visualizing and Analysing the Data
md_epic2 = nbformat.v4.new_markdown_cell("""# Epic 2: Visualizing and Analysing the Data
## Story 1: Import all required Python libraries for data manipulation, visualization, and machine learning.""")
code_epic2_s1 = nbformat.v4.new_code_cell("""import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib""")

md_epic2_s2 = nbformat.v4.new_markdown_cell("""## Story 2: Read and explore the dataset to understand its structure, features, and target variable.""")
code_epic2_s2 = nbformat.v4.new_code_cell("""display(df.head())
print(df.info())""")

md_epic2_s3 = nbformat.v4.new_markdown_cell("""## Story 3: Perform univariate analysis to study the distribution and characteristics of individual variables.""")
code_epic2_s3 = nbformat.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(12, 10))
sns.histplot(df['ANNUAL'], kde=True, ax=axes[0, 0], color='blue')
axes[0, 0].set_title('Distribution of Annual Rainfall')

sns.histplot(df['Temp'], kde=True, ax=axes[0, 1], color='green')
axes[0, 1].set_title('Distribution of Temperature')

sns.histplot(df['Cloud Cover'], kde=True, ax=axes[1, 0], color='gray')
axes[1, 0].set_title('Distribution of Cloud Cover')

sns.histplot(df['Humidity'], kde=True, ax=axes[1, 1], color='orange')
axes[1, 1].set_title('Distribution of Humidity')

plt.tight_layout()
plt.show()

sns.countplot(x='flood', data=df)
plt.title('Target Variable Distribution (Flood)')
plt.show()""")

md_epic2_s4 = nbformat.v4.new_markdown_cell("""## Story 4: Conduct multivariate analysis to identify relationships and dependencies among multiple features.""")
code_epic2_s4 = nbformat.v4.new_code_cell("""plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.show()""")

md_epic2_s5 = nbformat.v4.new_markdown_cell("""## Story 5: Perform descriptive statistical analysis to summarize key insights and trends within the dataset.""")
code_epic2_s5 = nbformat.v4.new_code_cell("""display(df.describe())""")


# Epic 3: Data Pre-Processing
md_epic3 = nbformat.v4.new_markdown_cell("""# Epic 3: Data Pre-Processing
## Story 1: Identify and handle missing values to improve data quality and consistency.
## Story 2: Detect and treat outliers that may negatively impact model performance.
## Story 3: Convert categorical variables into numerical representations suitable for machine learning algorithms.
## Story 4: Split the dataset into training and testing subsets for model training and evaluation.
## Story 5: Apply feature scaling techniques to normalize numerical features and improve model accuracy.""")

code_epic3 = nbformat.v4.new_code_cell("""# 1. Missing Values
print("Missing values:")
print(df.isnull().sum())
# Fill with median if any
df.fillna(df.median(), inplace=True)

# 2. Outliers (using IQR for continuous variables)
def handle_outliers(data, col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    data[col] = np.where(data[col] > upper_bound, upper_bound, data[col])
    data[col] = np.where(data[col] < lower_bound, lower_bound, data[col])

continuous_cols = ['Temp', 'Humidity', 'Cloud Cover', 'ANNUAL', 'Jan-Feb', 'Mar-May', 'Jun-Sep', 'Oct-Dec', 'avgjune', 'sub']
for col in continuous_cols:
    handle_outliers(df, col)

# 3. Convert Categorical variables (Already numeric here, but ready if needed)
# df = pd.get_dummies(df, drop_first=True)

# 4. Train-Test Split
X = df.drop('flood', axis=1)
y = df['flood']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data pre-processing completed.")""")

# Epic 4: Model Building
md_epic4 = nbformat.v4.new_markdown_cell("""# Epic 4: Model Building
## Story 1, 2, 3, 4: Train models (Decision Tree, Random Forest, KNN, XGBoost)
## Story 5: Compare performance
## Story 6: Select best model and save as .pkl""")

code_epic4 = nbformat.v4.new_code_cell("""models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
}

results = {}
best_model = None
best_accuracy = 0
best_model_name = ""

for name, model in models.items():
    # Note: Tree models and XGBoost don't strictly require scaling, but KNN does. 
    # For simplicity, using unscaled for trees, scaled for KNN.
    if name == 'KNN':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

print("\\nModel Comparison:")
for name, acc in results.items():
    print(f"{name}: {acc*100:.2f}%")

print(f"\\nBest Model selected: {best_model_name} with {best_accuracy*100:.2f}% accuracy")

# Save Best Model
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/best_model.pkl')
print(f"Model saved as 'models/best_model.pkl'")
""")

# Append cells to notebook
nb.cells.extend([
    md_epic1, code_epic1,
    md_epic2, code_epic2_s1, md_epic2_s2, code_epic2_s2, md_epic2_s3, code_epic2_s3, md_epic2_s4, code_epic2_s4, md_epic2_s5, code_epic2_s5,
    md_epic3, code_epic3,
    md_epic4, code_epic4
])

# Write notebook
with open('flood_analysis.ipynb', 'w') as f:
    nbformat.write(nb, f)

print("Created flood_analysis.ipynb successfully!")
