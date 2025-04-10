import numpy as np
import hdbscan
import pickle
from sklearn.preprocessing import StandardScaler
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")  # Use a non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from openTSNE import TSNE
from statistics import mode

sns.set_context('poster')
sns.set_style('white')
sns.set_color_codes()
plot_kwds = {'alpha' : 0.5, 's' : 80, 'linewidths':0}

scaler=StandardScaler()

red_=True # wether to reduce the dimensionality of the data or not

# reducer = umap.UMAP(n_neighbors=20, min_dist=0.2, n_components=128, metric='euclidean')
# reducer = umap.UMAP(n_neighbors=20, min_dist=0.05, n_components=32, metric='euclidean')
# reducer = umap.UMAP(n_neighbors=20, min_dist=0.1, n_components=24, metric='cosine')
reducer = umap.UMAP(n_neighbors=20, min_dist=0.7, n_components=90, metric='cosine')
# reducer = PCA(n_components=128)
# reducer = PCA(n_components=135)
# reducer = TSNE(
#     n_components = 3,
#     perplexity=30,
#     metric="euclidean",
#     n_jobs=4,
#     random_state=42,
#     verbose=False,
# )

# Function to shift and insert a value into a list
def shift_and_insert(arr, value):
    arr.pop(0)
    arr.append(value)
    return arr

def get_mode(arr):
    # Check if the array is empty
    if len(arr) == 0:
        return None

    # Calculate the mode    
    mode_value = mode(arr)
    return mode_value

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
    
    if red_:
        return reduced_encodings, labels
    elif not red_:
        return scaled_encodings, labels

#training cluster
# min_cluster_size=10, works
# min_cluster_size=20, min_samples=1, works 
# min_cluster_size=12, min_samples=1, works
# hdbscan.HDBSCAN(min_cluster_size=12, min_samples=20, prediction_data=True, metric='euclidean').fit(encodings)
# model = hdbscan.HDBSCAN(min_cluster_size=22, min_samples=2, prediction_data=True, metric='euclidean').fit(encodings)
def train_hdbscan(encodings, labels, plot=True, pkl_save=False):
    print(encodings)
    model = hdbscan.HDBSCAN(min_cluster_size=22, min_samples=2, prediction_data=True, metric='l2').fit(encodings)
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
    
    if red_:
        data = reduced
    elif not red_:
        data = scaled

    best_cluster, strengths = hdbscan.approximate_predict(clusterer, data)
    # final_labels = np.where(is_outlier == -1, -1, best_cluster)
    if plot:
        # encodings = np.vstack([reduced_data, reduced])  # Append new row
        palette = sns.color_palette()
        cluster_colors = [sns.desaturate(palette[col], sat)
                        if col >= 0 else (0.5, 0.5, 0.5) for col, sat in
                        zip(clusterer.labels_, clusterer.probabilities_)]
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(scaled_data[:, 0], scaled_data[:, 1], scaled_data[:, 2], c=cluster_colors, **plot_kwds)
        ax.scatter(reduced[0, 0], reduced[0, 1], reduced[0, 2],c='red', s=100, edgecolors='black', marker='x')
        ax.set_title("3D Clusters")
        plt.savefig("cluster_plot_detection.png", dpi=300)
    threshold = 0.57
    if strengths >threshold:
        return best_cluster, strengths
    elif strengths <threshold:
        return [-1] , [0.0]

if __name__ == '__main__':
    print("runningggggg..........")
    r,label = scale_encodings_and_reduce()
    model, labelIDs = train_hdbscan(r, label, pkl_save=True)    