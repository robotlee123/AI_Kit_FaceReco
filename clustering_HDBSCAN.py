import numpy as np
import hdbscan
import pickle
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")  # Use a non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import umap

sns.set_context('poster')
sns.set_style('white')
sns.set_color_codes()
plot_kwds = {'alpha' : 0.5, 's' : 80, 'linewidths':0}

scaler=StandardScaler()

# reducer = umap.UMAP(n_neighbors=20, min_dist=0.2, n_components=128, metric='euclidean')
reducer = umap.UMAP(n_neighbors=20, min_dist=0.05, n_components=32, metric='euclidean')

# Function to train HDBSCAN
def scale_encodings_and_reduce():
    # Properly load the pickle file
    with open("encodings.pkl", "rb") as f:
        data = pickle.load(f)  # No need for np.array()
    
    # Extract encodings safely
    encodings = [d["encoding"] for d in data if "encoding" in d]
    encodings = np.array(encodings)

    labels = [d["labels"] for d in data if "labels" in d]
    # print (labels)
    scaled_encodings=scaler.fit_transform(encodings)
    reduced_encodings = reducer.fit_transform(scaled_encodings)
    
    return reduced_encodings, labels

#training cluster
# min_cluster_size=10, works
# min_cluster_size=20, min_samples=1, works 
# min_cluster_size=12, min_samples=1, works
# hdbscan.HDBSCAN(min_cluster_size=12, min_samples=20, prediction_data=True, metric='euclidean').fit(encodings)
def train_hdbscan(encodings, labels, plot=True, pkl_save=False):
    model = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, prediction_data=True, metric='euclidean').fit(encodings)
    labelIDs = np.unique(model.labels_)
    c=0
    for i in model.labels_:
        if i == -1:
            c+=1
    print("[INFO] # noise points: {}".format(c))
    numUniqueFaces = len(labelIDs)
    print("[INFO] # unique faces: {}".format(labelIDs))
    print("[INFO] # unique faces: {}".format(numUniqueFaces))
    cluster_to_name = {}
    for name, encoding in zip(labels, encodings):
        idx = np.argmin(np.linalg.norm(encodings - encoding, axis=1))  # Find closest match
        label = model.labels_[idx]
        if label != -1:  # Ignore noise
            cluster_to_name[label] = name  # Direct mapping of cluster ID to name
            # if label not in cluster_to_name:
            #     cluster_to_name[label] = []  # Store names in a list
            # cluster_to_name[label].append(name)
    print("[INFO] # Cluster labels: {}".format(cluster_to_name))
    
    if plot:
        palette = sns.color_palette()
        cluster_colors = [sns.desaturate(palette[col], sat)
                        if col >= 0 else (0.5, 0.5, 0.5) for col, sat in
                        zip(model.labels_, model.probabilities_)]
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(encodings[:, 0], encodings[:, 1], encodings[:, 2], c=cluster_colors, **plot_kwds)
        ax.set_title("3D Clusters")
        plt.savefig("cluster_plot_training.png", dpi=300)
    if pkl_save:
        dict_of_models = {"hdbcluster": model, "cluster_colors": cluster_colors, "encodings": encodings}
        with open("for_viz.pkl", "wb") as file: 
            pickle.dump(dict_of_models, file)
    return model, cluster_to_name

# Function to classify a new face encoding
def classify_new_face(new_encoding, clusterer, scaled_data=[], plot=False):
    scaled = scaler.transform([new_encoding])
    reduced = reducer.transform(scaled) 
    best_cluster, strengths = hdbscan.approximate_predict(clusterer, reduced)
    threshold = 0.62
    
    if plot:
        # encodings = np.vstack([reduced_data, reduced])  # Append new row
        palette = sns.color_palette()
        cluster_colors = [sns.desaturate(palette[col], sat)
                        if col >= 0 else (0.5, 0.5, 0.5) for col, sat in
                        zip(clusterer.labels_, clusterer.probabilities_)]
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(scaled_data[:, 0], scaled_data[:, 1], scaled_data[:, 2], c=cluster_colors, **plot_kwds)
        ax.scatter(scaled[0, 0], scaled[0, 1], scaled[0, 2],c='red', s=100, edgecolors='black', marker='x')
        ax.set_title("3D Clusters")
        plt.savefig("cluster_plot_detection.png", dpi=300)
    if strengths >threshold :
        return best_cluster, strengths
    elif strengths <threshold :
        return [-1] , [0.0]

if __name__ == '__main__':
    print("runningggggg..........")
    r,label = scale_encodings_and_reduce()
    model, labelIDs = train_hdbscan(r, label, pkl_save=True)