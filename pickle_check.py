import pickle
import pandas as pd
import numpy as np

# Load the pickle file
with open("encodings.pkl", "rb") as file:
    data = pickle.load(file)

data = np.array(data)
print(data[:1])
