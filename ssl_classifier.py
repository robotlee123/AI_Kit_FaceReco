from sklearn.semi_supervised import LabelSpreading
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.preprocessing import StandardScaler

import numpy as np
import pickle

scaler=StandardScaler()
def train_ls():
        with open("encodings.pkl", "rb") as f:
                data = pickle.load(f)  # No need for np.array()

        # Extract encodings safely
        encodings = [d["encoding"] for d in data if "encoding" in d]
        encodings = np.array(encodings)

        scaled = scaler.fit_transform(encodings)

        labels = [d["labels"] for d in data if "labels" in d]

        unique_labels = np.unique(labels)

        iDs = []
        for label in labels:
                new_id = np.where(unique_labels == label)[0][0]  # Get the index of the label
                iDs.append(new_id)

        unique_labels = np.append(unique_labels, ['Unknown'])
        iDs = np.array(iDs)  # Convert list to NumPy array
        # Set percentage of labels to mask
        mask_percentage = 0.3  # e.g., 30% unlabeled

        # Compute number of labels to mask
        num_to_mask = int(mask_percentage * len(iDs))

        # Randomly choose indices to mask
        mask_indices = np.random.choice(len(iDs), size=num_to_mask, replace=False)
        iDs[mask_indices] = -1
        # print(iDs[:10])

        model = LabelSpreading(gamma=0.25, max_iter=20)
        model.fit(scaled, iDs)

        return model, unique_labels

def predict_ls(new_encoding, model,unique_labels):
        scaled = scaler.transform([np.array(new_encoding)])
        prediction = model.predict(scaled)
        proba = model.predict_proba(scaled)
        print(proba)
        name = unique_labels[prediction]
        return prediction, name

def train_rf():
        with open("encodings.pkl", "rb") as f:
                data = pickle.load(f)  # No need for np.array()

        # Extract encodings safely
        encodings = [d["encoding"] for d in data if "encoding" in d]
        encodings = np.array(encodings)

        scaled = scaler.fit_transform(encodings)

        labels = [d["labels"] for d in data if "labels" in d]

        unique_labels = np.unique(labels)

        iDs = []
        for label in labels:
                new_id = np.where(unique_labels == label)[0][0]  # Get the index of the label
                iDs.append(new_id)
        unique_labels = np.append(unique_labels, ['Unknown'])
        iDs = np.array(iDs)  # Convert list to NumPy array
        clf = RandomForestClassifier(n_estimators=10,oob_score=True)
        clf.fit(scaled, iDs)
        return clf, unique_labels

def predict_rf(new_encoding, clf, unique_labels):
        scaled = scaler.transform([np.array(new_encoding)])
        prediction = clf.predict(scaled)
        proba = clf.predict_proba(scaled)
        print(np.max(proba[0]))
        if np.max(proba[0]) < 0.6:
                prediction = -1
                name = ['Unknown']
        else:
                name = unique_labels[prediction]
        print(name)
        return name

def train_svc():
        with open("encodings.pkl", "rb") as f:
                data = pickle.load(f)  # No need for np.array()

        # Extract encodings safely
        encodings = [d["encoding"] for d in data if "encoding" in d]
        encodings = np.array(encodings)

        scaled = scaler.fit_transform(encodings)

        labels = [d["labels"] for d in data if "labels" in d]

        unique_labels = np.unique(labels)

        iDs = []
        for label in labels:
                new_id = np.where(unique_labels == label)[0][0]  # Get the index of the label
                iDs.append(new_id)
        unique_labels = np.append(unique_labels, ['Unknown'])
        iDs = np.array(iDs)  # Convert list to NumPy array
        clf = SVC(probability=True)
        clf.fit(scaled, iDs)
        return clf, unique_labels

def predict_svc(new_encoding, clf, unique_labels):
        scaled = scaler.transform([np.array(new_encoding)])
        prediction = clf.predict(scaled)
        proba = clf.predict_proba(scaled)
        print(np.max(proba[0]))
        if np.max(proba[0]) < 0.6:
                prediction = -1
                name = ['Unknown']
                print(np.max(proba[0]))
        else:
                name = unique_labels[prediction]
                print(np.max(proba[0]))
        proba_max = np.max(proba[0])
        return name, proba_max