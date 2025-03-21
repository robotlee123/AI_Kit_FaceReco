'''Face Clustering with lancedb connection Example code from GPT'''
import numpy as np
import hdbscan
import pickle
import lancedb
from lancedb.pydantic import LanceModel, Vector
import uuid
import cv2

# Face Recognition Schema
class FaceRecognitionSchema(LanceModel):
    id: str
    vector: Vector(512)
    entity_name: str

# Function to fetch all encodings from the database
def get_all_encodings(tbl):
    records = tbl.to_pandas()
    return np.stack(records["vector"]), records["entity_name"].tolist()

# Function to train HDBSCAN
def train_hdbscan(encodings, min_cluster_size=2):
    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean').fit(encodings)
    return model, model.labels_

# Function to compute cluster centroids
def get_cluster_centroids(encodings, labels):
    unique_labels = np.unique(labels[labels >= 0])
    centroids = {label: encodings[labels == label].mean(axis=0) for label in unique_labels}
    return centroids

# Function to classify a new face encoding
def classify_new_face(new_encoding, centroids, threshold=0.3):
    min_dist = float("inf")
    best_cluster = "Unknown"
    for cluster_id, centroid in centroids.items():
        dist = np.linalg.norm(new_encoding - centroid)
        if dist < min_dist and dist < threshold:
            min_dist = dist
            best_cluster = cluster_id
    return best_cluster

# Function to retrain HDBSCAN when new faces are added
def retrain_hdbscan(tbl):
    encodings, labels = get_all_encodings(tbl)
    model, cluster_labels = train_hdbscan(encodings)
    centroids = get_cluster_centroids(encodings, cluster_labels)
    with open("hdbscan_model.pkl", "wb") as f:
        pickle.dump(model, f)
    return model, cluster_labels, centroids

# Initialize LanceDB
db = lancedb.connect(uri=".temp/face_database")
table_name = "face"
tbl = db.open_table(table_name) if table_name in db.table_names() else db.create_table(table_name, schema=FaceRecognitionSchema)

# Train and save the initial model
encodings, _ = get_all_encodings(tbl)
if len(encodings) > 0:
    model, labels = train_hdbscan(encodings)
    centroids = get_cluster_centroids(encodings, labels)
    with open("hdbscan_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("centroid.pkl", "wb") as f:
        pickle.dump(centroids, f)
else:
    centroids = {}

# # Real-time face recognition using a saved HDBSCAN model
# with open("hdbscan_model.pkl", "rb") as f:
#     hdb_model = pickle.load(f)

# def recognize_from_camera(tbl, centroids):
#     cap = cv2.VideoCapture(0)
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         # Fake function for face detection and encoding extraction
#         face_encoding = np.random.rand(512)  # Simulated encoding
#         identity = classify_new_face(face_encoding, centroids)
#         print(f"Recognized: {identity}")
        
#         # Press 'q' to exit
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#     cap.release()
#     cv2.destroyAllWindows()

# recognize_from_camera(tbl, centroids)
