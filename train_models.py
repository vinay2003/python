import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
import os

# 1. Generate Synthetic Data
print("Generating synthetic data...")
np.random.seed(42)
num_samples = 2000

# Features
# Annual rainfall (mm): 500 to 4000
annual_rainfall = np.random.uniform(500, 4000, num_samples)
# Cloud visibility (0 to 10 scale, lower means more clouds/rain)
cloud_visibility = np.random.uniform(0, 10, num_samples)
# Seasonal rainfall (mm): 100 to 2000
seasonal_rainfall = np.random.uniform(100, 2000, num_samples)
# Humidity (%)
humidity = np.random.uniform(30, 100, num_samples)

# Target logic: higher rainfall, lower visibility, higher humidity -> higher chance of flood
# Creating a score to determine flood probability
flood_score = (annual_rainfall * 0.4) + (seasonal_rainfall * 0.5) + (humidity * 10) - (cloud_visibility * 100)

# Normalize score to create classes
threshold = np.percentile(flood_score, 70) # Top 30% are floods
flood = (flood_score > threshold).astype(int)

# Create DataFrame
df = pd.DataFrame({
    'annual_rainfall': annual_rainfall,
    'cloud_visibility': cloud_visibility,
    'seasonal_rainfall': seasonal_rainfall,
    'humidity': humidity,
    'flood': flood
})

# Add some noise to make it realistic (so accuracy isn't 100%)
noise_idx = np.random.choice(num_samples, size=int(0.1 * num_samples), replace=False)
df.loc[noise_idx, 'flood'] = 1 - df.loc[noise_idx, 'flood']

os.makedirs('data', exist_ok=True)
df.to_csv('data/flood_data.csv', index=False)
print("Data saved to data/flood_data.csv")

# 2. Train Models
print("\nPreparing models...")
X = df.drop('flood', axis=1)
y = df['flood']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
    "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
}

best_model = None
best_accuracy = 0
best_name = ""

print("\nTraining and Evaluating Classifiers...")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# K-Means Clustering (Skill Requirement Demo)
print("\nRunning K-Means Clustering (Unsupervised)...")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_test)
print("K-Means clustering completed.")

# PyTorch Neural Network (Skill Requirement Demo)
print("\nTraining PyTorch Neural Network...")
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

class FloodNet(nn.Module):
    def __init__(self):
        super(FloodNet, self).__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

net = FloodNet()
criterion = nn.BCELoss()
optimizer = optim.Adam(net.parameters(), lr=0.01)

for epoch in range(100):
    optimizer.zero_grad()
    outputs = net(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    test_outputs = net(X_test_tensor)
    predicted = (test_outputs > 0.5).float()
    pt_accuracy = (predicted == y_test_tensor).float().mean().item()
print(f"PyTorch NN Accuracy: {pt_accuracy * 100:.2f}%")

# Save the best model
os.makedirs('models', exist_ok=True)
model_path = 'models/best_model.pkl'
joblib.dump(best_model, model_path)
print(f"\nBest Model ({best_name}) saved to {model_path} with {best_accuracy * 100:.2f}% accuracy.")
