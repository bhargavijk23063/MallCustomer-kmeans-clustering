import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

print("Loading dataset...")
data = pd.read_csv("Mall_customers.csv")   # Change filename if needed

print("Dataset loaded successfully")

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

print("Finding optimal clusters using Elbow Method...")
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss)
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.show()

print("Applying K-Means (k=5)...")
kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)

print("Clustering completed successfully!")
print(data.head())

plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'], c=data['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Clusters")
plt.show()
