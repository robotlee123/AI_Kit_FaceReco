from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import BaggingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline

from umap import UMAP
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import numpy as np
import pickle
import csv
scaler=StandardScaler()
# reducer=PCA(n_components=128)
# reducer=PCA(n_components=64)
with open("encodings.pkl", "rb") as f:
        data = pickle.load(f)  # No need for np.array()
# Extract encodings safely
encodings = [d["encoding"] for d in data if "encoding" in d]
encodings = np.array(encodings)

scaled = scaler.fit_transform(encodings) # (x)
# data = reducer.fit_transform(data)

labels = [d["labels"] for d in data if "labels" in d]

unique_labels = np.unique(labels)

iDs = []
for label in labels:
        new_id = np.where(unique_labels == label)[0][0]  # Get the index of the label
        iDs.append(new_id)

iDs = np.array(iDs)  # Convert list to NumPy array (Y)
unique_labels = np.append(unique_labels, ['Unknown'])

def train_rf():
        clf = RandomForestClassifier(n_estimators=10,oob_score=True)
        clf.fit(scaled, iDs)
        return clf, unique_labels

def train_svc():
        clf = SVC(probability=True, kernel='sigmoid')
        clf.fit(scaled, iDs)

        return clf, unique_labels

def train_svc_bagging():
        # clf = BaggingClassifier(estimator=SVC(kernel='sigmoid'),n_estimators=20, random_state=0)
        clf = BaggingClassifier(estimator=SVC(kernel='sigmoid'),n_estimators=20, random_state=0)
        clf.fit(scaled, iDs)

        return clf, unique_labels

def similarity(new_encoding):
        new_scaled = scaler.transform([np.array(new_encoding)])
        similarities = cosine_similarity(new_scaled, scaled)[0]
        max_sim = np.max(similarities)
    
        if max_sim < 0.5:
                return False
        else:
                return True

def predict(new_encoding, clf, unique_labels):
        if not similarity(new_encoding):
                return ['Unknown'], [0.0]
        new_scaled = scaler.transform([np.array(new_encoding)])
        proba = clf.predict_proba(new_scaled)[0]
        prediction = [np.argmax(proba)]
        proba_max = [np.max(proba)]

        if proba_max[0] < 0.5:
                name = ['Unknown']
                proba_max = [0.0]
                # print(proba_max)
        else:
                name = unique_labels[prediction]
                # print(proba_max)
        
        return name, proba_max

if __name__ == "__main__":
    model, unique_labels = train_svc()

    