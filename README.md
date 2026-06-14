# Customer Segmentation using K-Means Clustering

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A professional machine learning project for segmenting mall customers into distinct, business-actionable groups using unsupervised learning. This repository contains the complete modular pipeline to load customer data, preprocess features, run the K-Means clustering algorithm, and generate analytical visualizations for business stakeholders.

---

## 📌 Project Overview & Problem Statement

For retail and consumer-facing businesses, a "one-size-fits-all" marketing strategy is inefficient and costly. Understanding distinct customer personas based on purchasing behaviors and financial profiles is crucial for design, product placement, and targeted marketing campaigns.

The goal of this project is to apply **unsupervised machine learning (K-Means Clustering)** to segment a dataset of 200 mall customers into distinct behavioral groups. By analyzing their financial profiles and spending patterns, we define clear customer personas that marketing teams can leverage to customize their promotions.

### Project Objectives
1. **Prepare and Clean Data**: Load, validate, and standardize features to build a clean ingestion pipeline.
2. **Execute Clustering**: Implement K-Means clustering to partition the customers into $K=5$ distinct segments.
3. **Map Semantic Labels**: Relabel mathematical cluster IDs into descriptive, business-friendly personas.
4. **Generate Analytics & Visuals**: Output the labeled customer base and save visualizations that clearly separate customer segments.

---

## 📂 Project Structure

The repository maintains a clean, standard data science layout:

```
├── data/
│   ├── Mall_Customers.csv            # Original raw customer dataset
│   └── segmented_customers.csv       # Segmented customer dataset with mapped labels
├── plots/
│   ├── customer_segments_2d.png      # 2D visual representation of segments (Income vs. Spending Score)
│   ├── customer_segments_3d.png      # 3D scatter plot of segments (Age, Income, Spending Score)
│   ├── clustering_metrics.png        # Within-Cluster Sum of Squares (WCSS) Elbow plot
│   ├── distributions.png             # Density/distribution plots for Age, Income, and Spending
│   ├── gender_distribution.png       # Proportion of Male vs. Female customers
│   └── pairwise_relationships.png    # Pairwise seaborn scatter matrix of all features
├── archive.zip                       # Zip archive containing Mall_Customers.csv
├── customer_segmentation.py          # Complete pipeline execution script
├── requirements.txt                  # Python package dependency list
├── .gitignore                        # Python-specific file exclusion rules
└── README.md                         # Main repository documentation (this file)
```

---

## 📊 Dataset Description

The analysis uses the **Mall Customers Dataset** (available under [data/Mall_Customers.csv](file:///c:/Users/welcome/Desktop/c2_SC/data/Mall_Customers.csv)), which consists of **200 customer profiles** with the following explanatory features:

*   `CustomerID`: Unique numerical identifier for each customer.
*   `Gender`: Categorical variable (`Male` / `Female`).
*   `Age`: Numerical age of the customer (years).
*   `Annual Income (k$)`: Annual income of the customer in thousands of dollars.
*   `Spending Score (1-100)`: A rating assigned by the mall based on customer behavior and spending history.

---

## 🛠️ Technology Stack & Libraries

The project is implemented in **Python** using the following core scientific computing libraries:
- **[pandas](https://pandas.pydata.org/)** (v2.0.0+): Data manipulation, loading, and structured dataframe operations.
- **[numpy](https://numpy.org/)** (v1.24.0+): Numerical computation and multi-dimensional array operations.
- **[scikit-learn](https://scikit-learn.org/)** (v1.2.0+): Feature preprocessing (`StandardScaler`) and clustering modeling (`KMeans`).
- **[matplotlib](https://matplotlib.org/)** (v3.7.0+): Custom figure layouts and static plots.
- **[seaborn](https://seaborn.pydata.org/)** (v0.12.0+): High-level statistical charts and aesthetic style themes.

---

## 🚀 Installation & Local Setup

Follow these steps to run the customer segmentation pipeline locally on your system:

### Prerequisites
*   Python 3.9 or higher installed on your local machine.
*   Git CLI tool.

### Setup Steps
1.  **Clone the repository and enter the directory**:
    ```bash
    git clone <your-repository-url>
    cd c2_SC
    ```

2.  **Create and activate a virtual environment**:
    *   **Windows**:
        ```powershell
        python -m venv .venv
        .venv\Scripts\activate
        ```
    *   **macOS/Linux**:
        ```bash
        python3 -m venv .venv
        source .venv/bin/activate
        ```

3.  **Install dependencies**:
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt
    ```

4.  **Execute the main script**:
    ```bash
    python customer_segmentation.py
    ```

Upon running, the script will:
*   Extract the raw data from `archive.zip` to `data/Mall_Customers.csv` (if not already extracted).
*   Execute the preprocessing and clustering pipeline.
*   Output the customer assignments to stdout and save the result as `data/segmented_customers.csv`.
*   Generate the 2D cluster scatter plot and save it to `plots/customer_segments_2d.png`.
*   Launch an interactive visualization window showing the mapped segments.

---

## 📈 Analysis & Visualization Outputs

### 1. Customer Personas (Target Cluster Mapping)
Based on `Annual Income` and `Spending Score`, the pipeline groups customers into 5 business segments:

| Cluster Label | Persona Description | Spending Behavior | Income Profile |
| :--- | :--- | :--- | :--- |
| **Cluster 1** | Target Retail Stars | **High (70+)** | **High (>70k)** |
| **Cluster 2** | Careful Consumers | **Low (<40)** | **High (>70k)** |
| **Cluster 3** | Impulsive Buyers | **High (70+)** | **Low (<40k)** |
| **Cluster 4** | Frugal Customers | **Low (<40)** | **Low (<40k)** |
| **Cluster 5** | Average/Middle Ground | **Average (40-70)**| **Average (40-70k)**|

### 2. Output Visualizations
*   **Segment Visualization**: Refer to [plots/customer_segments_2d.png](file:///c:/Users/welcome/Desktop/c2_SC/plots/customer_segments_2d.png) to view the cluster boundaries, data point distribution, and coordinates of the cluster centroids (marked as yellow stars).
*   **3D Space Representation**: View [plots/customer_segments_3d.png](file:///c:/Users/welcome/Desktop/c2_SC/plots/customer_segments_3d.png) to explore how Age aligns with Income and Spending Score.
*   **Feature Distribution**: View [plots/distributions.png](file:///c:/Users/welcome/Desktop/c2_SC/plots/distributions.png) and [plots/gender_distribution.png](file:///c:/Users/welcome/Desktop/c2_SC/plots/gender_distribution.png) to see the dataset's overall demographic split.

---

## 💡 Code Modularity & Improvements
To make the project production-ready and maintainable, we recommend the following structural improvements:
*   **Modularization**: Split the monolithic [customer_segmentation.py](file:///c:/Users/welcome/Desktop/c2_SC/customer_segmentation.py) script into a structured package:
    - `src/data_processing.py` (Ingestion & scaling)
    - `src/model_trainer.py` (K-Means training & labeling)
    - `src/plotting.py` (Matplotlib/Seaborn graph helpers)
*   **Configuration Manager**: Externalize model parameters (e.g. $K=5$, random states, paths) into a `config.yaml` file.
*   **CLI Parser**: Incorporate python's `argparse` to allow parameter tuning directly from terminal command execution.
*   **Telemetry**: Integrate Python's `logging` module to capture warnings, info logs, and pipeline steps to log files rather than using standard `print()` statements.

---

## 🚀 Future Roadmap & Enhancements
- [ ] Implement **Elbow Method** and **Silhouette Analysis** code dynamically inside the script to find the optimal $K$ values.
- [ ] Experiment with other unsupervised algorithms such as **DBSCAN** or **Agglomerative Hierarchical Clustering** and compare silhouette scores.
- [ ] Build a simple web-based dashboard using **Streamlit** to allow users to interactively filter customer groups by age/gender.

---

## 👥 Author
*   **Your Name** - [GitHub Profile](https://github.com/your-username) / [LinkedIn Profile](https://linkedin.com/in/your-profile)
