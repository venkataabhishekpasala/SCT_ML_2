import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def setup_directories():
    """Ensure data and plots directories exist."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

def extract_dataset():
    """Extract Mall_Customers.csv from archive.zip if not already extracted."""
    csv_path = os.path.join("data", "Mall_Customers.csv")
    zip_path = "archive.zip"
    if os.path.exists(csv_path):
        return csv_path
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extract("Mall_Customers.csv", "data")
        return csv_path
    else:
        raise FileNotFoundError(f"Neither '{csv_path}' nor '{zip_path}' was found in the workspace directory.")

def map_clusters(df, centroids_2d):
    """Map arbitrary K-Means cluster labels to the user's target definitions.
    
    Target Mapping:
    Cluster 1: High income, high spending customers.
    Cluster 2: High income, low spending customers.
    Cluster 3: Low income, high spending customers.
    Cluster 4: Low income, low spending customers.
    Cluster 5: Average income, average spending customers.
    """
    mapping = {}
    for i, centroid in enumerate(centroids_2d):
        inc, spend = centroid[0], centroid[1]
        if inc > 70 and spend > 70:
            mapping[i] = 1 # Cluster 1
        elif inc > 70 and spend < 40:
            mapping[i] = 2 # Cluster 2
        elif inc < 40 and spend > 70:
            mapping[i] = 3 # Cluster 3
        elif inc < 40 and spend < 40:
            mapping[i] = 4 # Cluster 4
        else:
            mapping[i] = 5 # Cluster 5
            
    df['Cluster_2D_Mapped'] = df['Cluster_2D'].map(mapping)
    
    # Store centroids in the correct order (1 to 5)
    mapped_centroids = {}
    for old_id, new_id in mapping.items():
        mapped_centroids[new_id] = centroids_2d[old_id]
        
    return df, mapped_centroids

def main():
    # 1. Setup & Data Loading
    setup_directories()
    try:
        csv_path = extract_dataset()
    except Exception as e:
        print(f"Error extracting dataset: {e}")
        return
        
    df = pd.read_csv(csv_path)
    
    # 2. Run K-Means Clustering on Annual Income and Spending Score
    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit K-Means with k=5 clusters
    kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
    df['Cluster_2D'] = kmeans.fit_predict(X_scaled)
    
    # Get centroids in original scale
    centroids_scaled = kmeans.cluster_centers_
    centroids = scaler.inverse_transform(centroids_scaled)
    
    # Map clusters to requested order
    df, mapped_centroids = map_clusters(df, centroids)
    
    # Save the segmented customer data
    output_path = os.path.join("data", "segmented_customers.csv")
    df.to_csv(output_path, index=False)
    
    # -------------------------------------------------------------------------
    # OUTPUT 1: Cluster Assignment for Each Customer
    # -------------------------------------------------------------------------
    print("=================================================================================")
    print("1. Cluster Assignment for Each Customer")
    print("=================================================================================")
    print(f"{'CustomerID':<12} | {'Gender':<8} | {'Age':<4} | {'Annual Income (k$)':<18} | {'Spending Score (1-100)':<22} | {'Assigned Cluster':<12}")
    print("-" * 90)
    
    cluster_meanings = {
        1: "Cluster 1 (High income, high spending)",
        2: "Cluster 2 (High income, low spending)",
        3: "Cluster 3 (Low income, high spending)",
        4: "Cluster 4 (Low income, low spending)",
        5: "Cluster 5 (Average income, average spending)"
    }
    
    for _, row in df.iterrows():
        cluster_id = int(row['Cluster_2D_Mapped'])
        meaning = cluster_meanings[cluster_id]
        print(f"{int(row['CustomerID']):<12} | {row['Gender']:<8} | {int(row['Age']):<4} | {int(row['Annual Income (k$)']):<18} | {int(row['Spending Score (1-100)']):<22} | {meaning:<12}")
        
    # -------------------------------------------------------------------------
    # OUTPUT 2: Cluster Visualization
    # -------------------------------------------------------------------------
    print("\n=================================================================================")
    print("2. Cluster Visualization")
    print("=================================================================================")
    print("Generating a scatter plot showing customers grouped into 5 clusters...")
    print("Interpretation:")
    print("  - Cluster 1 (Blue): High income, high spending customers.")
    print("  - Cluster 2 (Orange): High income, low spending customers.")
    print("  - Cluster 3 (Purple): Low income, high spending customers.")
    print("  - Cluster 4 (Red): Low income, low spending customers.")
    print("  - Cluster 5 (Green): Average income, average spending customers.")
    print("  - Centroids (Yellow Stars): Coordinates of cluster centers.")
    
    # Set plot style and colors
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 8))
    
    colors = {
        1: "#1f77b4", # Blue
        2: "#ff7f0e", # Orange
        3: "#9467bd", # Purple
        4: "#d62728", # Red
        5: "#2ca02c"  # Green
    }
    
    # Plot customer scatter
    for cid in range(1, 6):
        c_data = df[df['Cluster_2D_Mapped'] == cid]
        plt.scatter(
            c_data['Annual Income (k$)'], 
            c_data['Spending Score (1-100)'],
            s=80, 
            c=colors[cid], 
            label=cluster_meanings[cid],
            alpha=0.85,
            edgecolors='black',
            linewidths=0.5
        )
        
    # Plot centroids
    centroid_coords = np.array([mapped_centroids[cid] for cid in range(1, 6)])
    plt.scatter(
        centroid_coords[:, 0], 
        centroid_coords[:, 1], 
        s=300, 
        c='yellow', 
        marker='*', 
        edgecolors='black', 
        linewidths=1.5,
        label='Centroids'
    )
    
    plt.title('Customer Segments (Annual Income vs Spending Score)', fontsize=15, pad=15)
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend(frameon=True, facecolor='white', edgecolor='gray')
    
    # Save the plot
    plot_path = os.path.join("plots", "customer_segments_2d.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f" -> The plot has been successfully saved to: {plot_path}")
    
    # -------------------------------------------------------------------------
    # OUTPUT 3: Centroid Values
    # -------------------------------------------------------------------------
    print("\n=================================================================================")
    print("3. Centroid Values")
    print("=================================================================================")
    print("The coordinates of the cluster centers identified by the K-means algorithm:")
    for cid in range(1, 6):
        coord = mapped_centroids[cid]
        print(f"  - Cluster {cid} Centroid: Annual Income = {coord[0]:.2f} k$, Spending Score = {coord[1]:.2f}")
        
    print("\nSegmented data saved to 'data/segmented_customers.csv'.")
    print("=================================================================================")
    
    # Open interactive window
    try:
        print("\nOpening interactive visualization window. Please close the plot window to complete the script.")
        plt.show()
    except Exception as e:
        print(f" -> Headless execution detected. Interactive plot skipped. Details: {e}")

if __name__ == "__main__":
    main()
