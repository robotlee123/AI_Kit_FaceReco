from sklearn.cluster import DBSCAN
import pickle
import numpy as np

def get_all_encodings(tbl):
    records = tbl.to_pandas()
    return np.stack(records["vector"]), records["entity_name"].tolist()

# Function to train HDBSCAN
def train_hdbscan():
    data = pickle.loads(open("encodings.pkl", "rb").read())
    data = np.array(data)
    encodings = [d["encoding"] for d in data]
    clt = DBSCAN(eps=9.0, min_samples=5, n_jobs=-1)
    clt.fit_predict(encodings)
    labelIDs = np.unique(clt.labels_)
    numUniqueFaces = len(np.where(labelIDs > -1)[0])
    print("[INFO] # unique faces: {}".format(labelIDs))
    return clt, labelIDs

# Function to classify a new face encoding
def classify_new_face(new_encoding, clusterer):
    best_cluster = clusterer.fit_predict([new_encoding])
    return best_cluster
