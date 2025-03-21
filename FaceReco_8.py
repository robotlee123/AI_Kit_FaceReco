'''clustering with Firebase integration and multiprocessing'''
import degirum as dg
import degirum_tools

import cv2
from picamera2 import Picamera2

import numpy as np

import lancedb
from lancedb.pydantic import LanceModel, Vector
import uuid
from typing import List, Dict, Any
import logging
from pathlib import Path

import firebase_admin
from firebase_admin import credentials
from firebase_admin import db as dbf
import random
import datetime
from time import sleep

from multiprocessing import Manager
import threading

import clustering_HDBSCAN as clustering

# Configure logging for better output control
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define a frame generator: a function that yields frames from the Picamera2
def frame_generator():
    picam2 = Picamera2()

    # Configure the camera (optional: set the resolution or other settings)
    picam2.configure(picam2.create_preview_configuration({'format': 'RGB888', "size": (640, 480)}))

    # Start the camera
    picam2.start()

    try:
        while True:
            # Capture a frame as a numpy array
            frame = picam2.capture_array()
            # Yield the frame
            yield frame
    finally:
        picam2.stop()  # Stop the camera when the generator is closed
# Function to align and crop detected faces
def align_and_crop(img, landmarks, image_size=112):
    """
    Align and crop the face from the image based on the given landmarks.

    Args:
        img (np.ndarray): The full image (not the cropped bounding box). This image will be transformed.
        landmarks (List[np.ndarray]): List of 5 keypoints (landmarks) as (x, y) coordinates. These keypoints typically include the eyes, nose, and mouth.
        image_size (int, optional): The size to which the image should be resized. Defaults to 112. It is typically either 112 or 128 for face recognition models.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The aligned face image and the transformation matrix.
    """
    # Define the reference keypoints used in ArcFace model, based on a typical facial landmark set.
    _arcface_ref_kps = np.array(
        [
            [38.2946, 51.6963],  # Left eye
            [73.5318, 51.5014],  # Right eye
            [56.0252, 71.7366],  # Nose
            [41.5493, 92.3655],  # Left mouth corner
            [70.7299, 92.2041],  # Right mouth corner
        ],
        dtype=np.float32,
    )

    # Ensure the input landmarks have exactly 5 points (as expected for face alignment)
    assert len(landmarks) == 5

    # Validate that image_size is divisible by either 112 or 128 (common image sizes for face recognition models)
    assert image_size % 112 == 0 or image_size % 128 == 0

    # Adjust the scaling factor (ratio) based on the desired image size (112 or 128)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0  # No horizontal shift for 112 scaling
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio  # Horizontal shift for 128 scaling

    # Apply the scaling and shifting to the reference keypoints
    dst = _arcface_ref_kps * ratio
    dst[:, 0] += diff_x  # Apply the horizontal shift

    # Estimate the similarity transformation matrix to align the landmarks with the reference keypoints
    M, inliers = cv2.estimateAffinePartial2D(np.array(landmarks), dst, ransacReprojThreshold=1000)
    assert np.all(inliers == True)
    
    # Apply the affine transformation to the input image to align the face
    aligned_img = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)

    return aligned_img, M
# Function that sends data to firebase
def firebase_upload(Global):
    databaseURL = "https://face-gps-track-default-rtdb.asia-southeast1.firebasedatabase.app/"
    cred = credentials.Certificate('/home/binusaso/Desktop/AI_Kit_FaceReco/face-gps-track-firebase-adminsdk-fbsvc-9a6a2c59ff.json')
    firebase_admin.initialize_app(cred, {
        'databaseURL': databaseURL
    })

    ref = dbf.reference('/')
    while not Global.is_exit:
        if Global.detection != '':
            id_ = Global.detection
            # id_ = "pakPuji"
            # print(id_)
            x = datetime.datetime.now()
            year = x.strftime("%Y")
            month = x.strftime("%m")
            day = x.strftime("%d")
            hours = x.strftime("%H")
            minutes = x.strftime("%M")
            seconds = x.strftime("%S")
            ms = x.strftime("%f")
            x = random.uniform(106.664, 106.690)
            y = random.uniform(-6.247, -6.270)
            ref.child(id_).push({
                'Location' : [round(x,3), round(y,3)],
                "time": {
                    "year": year,
                    "month": month,
                    "day": day,
                    "hours": hours,
                    "minutes": minutes,
                    "seconds": seconds,
                    "ms": ms
                }
            })
            sleep(0.5)
            Global.detection = ''

# database related parameters
top_k = 1
field_name = "vector"
metric_type = "cosine"
# Database and table setup
uri = ".temp/face_database"
table_name = "face"

# Path to the directory containing the sample dataset for indexing.
input_path = "/home/binusaso/Desktop/AI_Kit_FaceReco/faces"



# cluster
# training phase
result_scaled, true_labels = clustering.scale_encodings_and_reduce()
model, cluster_labels = clustering.train_hdbscan(result_scaled, true_labels)
# end of trainig phase

# Specify the model name 
# retinaface_mobilenet doesnot work properly
face_det_model_name = "scrfd_10g--640x640_quant_hailort_hailo8l_1"
face_rec_model_name = "arcface_mobilefacenet--112x112_quant_hailort_hailo8l_1"

# Specify the inference host address
inference_host_address = "@local"  # Use "@cloud" for cloud inference
zoo_url = "/home/binusaso/Desktop/AI_Kit_FaceReco/models"
token = ''  # Leave empty for local inference

# Load the face detection model
face_det_model = dg.load_model(
    model_name=face_det_model_name,
    inference_host_address=inference_host_address,
    zoo_url=zoo_url,
    token=token, 
    overlay_color=(0, 255, 0)  # Green color for bounding boxes
)

face_rec_model = dg.load_model(
    model_name=face_rec_model_name,
    inference_host_address=inference_host_address,
    zoo_url=zoo_url,
    token=token
)

if __name__ == '__main__':
    Global = Manager().Namespace()
    Global.detection = ''
    Global.is_exit = False
    p = []
    p.append(threading.Thread(target=firebase_upload, args=(Global,)))
    p[0].start()

    logging.info(f"Start inference loop")
    try:
        while not Global.is_exit:
            with degirum_tools.Display("Camera") as view:
                for result in face_det_model.predict_batch(frame_generator()):
                    if result.results:
                        aligned_faces = []
                        for face in result.results:
                            landmarks = [landmark["landmark"] for landmark in face["landmarks"]]
                            aligned_face, _ = align_and_crop(result.image, landmarks)  # Align and crop face
                            aligned_faces.append(aligned_face)

                        for face, face_embedding in zip(result.results, face_rec_model.predict_batch(aligned_faces)):
                            # Extract embedding
                            embedding = face_embedding.results[0]["data"][0]  

                            #Clustering based identification
                            cluster_label, str_ = clustering.classify_new_face(np.array(embedding), model, result_scaled)
                            Cluster_identity = cluster_labels.get(cluster_label[0], 'Unknown')
                            print('-/-/' *20)
                            print(f"ClusterProbability, classID: {round(str_[0],2), Cluster_identity}")
                            
                            # labels in the preview
                            face["label"] = Cluster_identity # Assign the first label
                            face["score"] = str_[0]  # Assign the first score
                            
                            #labels flag
                            if Cluster_identity != "Unknown":    
                                Global.detection = Cluster_identity
                            else:
                                Global.detection = ''

                    view.show(result.image_overlay)
                    
            Global.is_exit = True
    except KeyboardInterrupt:
        Global.is_exit = True
    finally:
        Global.is_exit = True
    logging.info(f"Stopping")