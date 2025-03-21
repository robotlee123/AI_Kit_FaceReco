'''Face Clustering Example code from GPT'''
import hdbscan
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

def train_hdbscan(face_encodings, min_cluster_size=2, min_samples=1):
    """
    Trains an HDBSCAN model on face encodings.
    
    Args:
        face_encodings (np.ndarray): Array of face embeddings.
        min_cluster_size (int): Minimum number of samples to form a cluster.
        min_samples (int): Minimum samples for a point to be a core point.

    Returns:
        model (HDBSCAN): Trained HDBSCAN model.
        labels (list): Cluster labels for each encoding (-1 means noise/unclustered).
    """
    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, 
                            min_samples=min_samples, 
                            metric="euclidean", 
                            cluster_selection_method='eom')
    labels = model.fit_predict(face_encodings)
    return model, labels

def save_hdbscan_model(model, filename="hdbscan_model.pkl"):
    """Saves the trained HDBSCAN model to a file."""
    with open(filename, "wb") as f:
        pickle.dump(model, f)

def load_hdbscan_model(filename="hdbscan_model.pkl"):
    """Loads a trained HDBSCAN model from a file."""
    with open(filename, "rb") as f:
        return pickle.load(f)

def get_cluster_centroids(face_encodings, labels):
    """
    Computes centroids for each cluster.
    
    Args:
        face_encodings (np.ndarray): Array of face encodings.
        labels (list): Cluster labels.

    Returns:
        dict: Mapping of cluster label to its centroid vector.
    """
    unique_labels = set(labels) - {-1}  # Exclude noise points (-1)
    centroids = {}
    
    for label in unique_labels:
        cluster_encodings = face_encodings[np.array(labels) == label]
        centroids[label] = np.mean(cluster_encodings, axis=0)  # Compute centroid
    
    return centroids

def classify_new_face(new_encoding, centroids, threshold=0.3):
    """
    Classifies a new face encoding using the closest cluster centroid.
    
    Args:
        new_encoding (np.ndarray): Face encoding to classify.
        centroids (dict): Mapping of cluster label to centroid.
        threshold (float): Minimum similarity to assign a cluster.

    Returns:
        str: Cluster ID or 'Unknown'.
    """
    if not centroids:
        return "Unknown"

    # Compute cosine similarity with all cluster centroids
    centroid_vectors = np.array(list(centroids.values()))
    similarity_scores = cosine_similarity([new_encoding], centroid_vectors)[0]

    # Get best match
    best_match_idx = np.argmax(similarity_scores)
    best_match_label = list(centroids.keys())[best_match_idx]

    # Apply threshold
    return best_match_label if similarity_scores[best_match_idx] > threshold else "Unknown"


# Sample face encodings (5 sample vectors of length 512)
np.random.seed(42)
face_encodings = np.random.rand(10, 512)  # Simulating 10 face embeddings

# Train HDBSCAN
model, labels = train_hdbscan(face_encodings, min_cluster_size=2)

# Print clustering results
print("Cluster labels:", labels)

# Save and reload model
save_hdbscan_model(model)
loaded_model = load_hdbscan_model()

# Compute cluster centroids
centroids = get_cluster_centroids(face_encodings, labels)
print("Computed centroids:", centroids)

# Classify a new face encoding
new_face = np.random.rand(512)  # Simulate a new face embedding
cluster_id = classify_new_face(new_face, centroids)
print("New face classified as:", cluster_id)
