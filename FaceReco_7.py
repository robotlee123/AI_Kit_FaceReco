'''facerecognition + clustering with Firebase integration and multiprocessing'''
import degirum as dg
import degirum_tools

import cv2
from picamera2 import Picamera2
from libcamera import Transform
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
import pandas as pd
from openpyxl import load_workbook
import os
os.system('cls' if os.name == 'nt' else 'clear')

# Configure logging for better output control
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

data_list = []

# Function to match detected faces with faces in database
def identify_faces(
    embeddings: List[np.ndarray],  # List of NumPy arrays representing face embeddings
    tbl: Any,                      # The database or table object supporting the search method
    field_name: str,               # Name of the vector column in the database
    metric_type: str,              # Metric type for distance calculation (e.g., "cosine", "euclidean")
    top_k: int,                    # Number of top results to fetch from the database
    threshold: float = 0.62        # Distance threshold for assigning labels
) -> List[str]:
    """
    Identifies faces by searching for the nearest embeddings in the database and assigning labels.

    Args:
        embeddings (List[np.ndarray]): List of NumPy arrays representing face embeddings.
        tbl (Any): Database or table object supporting search functionality.
        field_name (str): Name of the vector column to search against.
        metric_type (str): Distance metric to use (e.g., "cosine", "euclidean").
        top_k (int): Number of top results to retrieve.
        threshold (float, optional): Minimum similarity score for assigning a known label. Defaults to 0.3.

    Returns:
        List[str]: List of labels for the provided embeddings. Returns "Unknown" for embeddings below the threshold.
    """
    identities = []  # List to store the assigned labels
    similarity_scores = []  # List to store the similarity scores

    for embedding in embeddings:
        # Perform database search
        search_result = (
            tbl.search(
                embedding,
                vector_column_name=field_name
            )
            .metric(metric_type)
            .limit(top_k)
            .to_list()
        )

        # Check if search_result has any entries
        if not search_result:
            identities.append("Unknown")
            continue

        # Calculate the similarity score
        similarity_score = round(1 - search_result[0]["_distance"], 6)

        # Assign a label based on the similarity threshold
        identity = search_result[0]["entity_name"] if similarity_score >= threshold else "Unknown"

        # Append the label to the results list
        identities.append(identity)
        similarity_scores.append(similarity_score)
    return identities, similarity_scores
# Class to convert face detection results to database records
class FaceRecognitionSchema(LanceModel):
    id: str  # Unique identifier for each entry
    vector: Vector(512)  # Face embeddings, fixed size of 512
    entity_name: str  # Name of the entity

    @classmethod
    def prepare_face_records(cls, face_embeddings: List[Dict], entity_name: str) -> List['FaceRecognitionSchema']:
        """
        Converts a list of face detection results to a list of FaceRecognitionSchema instances.

        Args:
            face_embeddings (List[Dict]): List of face embeddings.
            entity_name (str): Name of the entity.

        Returns:
            List[FaceRecognitionSchema]: List of formatted instances.
        """
        if not face_embeddings:
            return []

        formatted_records = []
        for embedding in face_embeddings:
            formatted_records.append(
                cls(
                    id=str(uuid.uuid4()),  # Generate a unique ID
                    vector=np.array(embedding, dtype=np.float32),  # Convert embedding to float32 numpy array
                    entity_name=entity_name
                )
            )
        return formatted_records
# Function to populate database
def populate_database_from_images(
    input_path: str,
    face_det_model: Any,
    face_rec_model: Any,
    tbl: Any  # LanceDB table object
) -> None:
    """
    Iterates over images in a directory, detects faces, generates embeddings,
    and populates the database with face records.

    Args:
        input_path (str): Path to the directory containing image files.
        face_det_model (Any): Face detection and keypoints model.
        face_rec_model (Any): Face re-identification model.
        tbl (Any): LanceDB table object.
    """
    path = Path(input_path)
    num_entities = 0  # Counter for the number of entities added to the database

    # Find all image files in the directory and subdirectories
    image_files = [str(file) for file in path.rglob("*") if file.suffix.lower() in (".png", ".jpg", ".jpeg")]
    identities = [file.stem.split("_")[0] for file in path.rglob("*") if file.suffix.lower() in (".png", ".jpg", ".jpeg")]
    print(image_files, identities)
    if not image_files:
        logging.warning(f"No image files found in {input_path}.")
        return

    for identity, detected_faces in zip(identities, face_det_model.predict_batch(image_files)):
        try:
            print(identity, detected_faces.info)
            # Count number of detected faces
            num_faces = len(detected_faces.results)

            # Skip images with more than one face
            if num_faces > 1:
                logging.warning(f"Skipped {detected_faces.info} as it contains more than one face ({num_faces} faces detected).")
                continue
            elif num_faces == 0:
                logging.warning(f"Skipped {detected_faces.info} as no faces were detected.")
                continue

            # Process the single detected face
            result = detected_faces.results[0]

            # Generate face embedding
            aligned_img, _ = align_and_crop(detected_faces.image, [landmark["landmark"] for landmark in result["landmarks"]])
            face_embedding = face_rec_model(aligned_img).results[0]["data"][0]
            
            # Prepare records for the database
            records = FaceRecognitionSchema.prepare_face_records([face_embedding], identity)

            # Add records to the database if valid
            if records:
                tbl.add(data=records)
                num_entities += len(records)
            else:
                logging.warning(f"No valid records generated for {detected_faces.info}.")

        except Exception as e:
            logging.error(f"Error processing {identity}: {e}", exc_info=True)

    # Log summary
    logging.info(f"Successfully added {num_entities} entities to the database table.")
    total_entities = tbl.count_rows()
    logging.info(f"The table now contains {total_entities} entities.")
# Define a frame generator: a function that yields frames from the Picamera2
def frame_generator():
    picam2 = Picamera2()

    # Configure the camera (optional: set the resolution or other settings)
    
    
    config = picam2.create_video_configuration(
        main={'format': 'RGB888',"size":(640,480)}, 
        transform=Transform(hflip = True, vflip = False)
        )
    picam2.configure(config)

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

# Connect to the database
db = lancedb.connect(uri=uri)
tbl = db.open_table(table_name)
# Initialize the table
if table_name not in db.table_names():
    tbl = db.create_table(table_name, schema=FaceRecognitionSchema)
else:
    tbl = db.open_table(table_name)
    schema_fields = [field.name for field in tbl.schema]
    if schema_fields != list(FaceRecognitionSchema.model_fields.keys()):
        raise RuntimeError(f"Table {table_name} has a different schema.")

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
    window_length = 20

    list_of_name = []
    for x in range(window_length):
        list_of_name.append("Unknown")

    logging.info(f"Start inference loop")
    try:
        while not Global.is_exit:
            with degirum_tools.Display("Camera") as view:
                for result in face_det_model.predict_batch(frame_generator()):
                    if result.results:
                        # print(result.results)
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
                            print(f"ClusterProbability, classID: {round(str_[0],4), Cluster_identity}")
                            
                            # Filtering for outlier
                            clustering.shift_and_insert(list_of_name, Cluster_identity)
                            mode = clustering.get_mode(list_of_name)
                            print(f"filtered identity: {mode}")

                            #Distance based identification
                            Reco_identity, Reco_score = identify_faces([embedding], tbl, field_name, metric_type, top_k)
                            if Reco_identity == ['Unknown']:
                                Reco_identity = ['Unknown']
                                Reco_score = [0.0]
                            print(f"FaceRecoProbability, classID: {Reco_score[0], Reco_identity[0]}")
                            print('-/-/' *20)

                            # labels in the preview
                            face["label"] = Cluster_identity + ', ' + Reco_identity[0]  # Assign the first label
                            face["score"] = Reco_score[0]  # Assign the first score
                            
                            # Store identity and score for logging
                            data_list.append([Cluster_identity, str_[0], Reco_identity[0], Reco_score[0]])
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

    # Save the data to an Excel file
    data_array = np.array(data_list, dtype=object)
    df = pd.DataFrame(
        data_array, 
        columns=[
            'identity_cluster', 
            'score_cluster', 
            'identity_facereco', 
            'score_facereco'
            ]
        )
    
    df['score_cluster'] = df['score_cluster'].astype(float)
    df['score_facereco'] = df['score_facereco'].astype(float)
    
    df['identity_cluster'] = df['identity_cluster'].astype(str)
    df['identity_facereco'] = df['identity_facereco'].astype(str)

    file_name = "face_recognition_log.xlsx"
    df.to_excel(file_name, index=False, engine='openpyxl', float_format="%.6f")
    
    # Load the workbook to modify it
    wb = load_workbook(file_name)
    ws = wb.active

    # Find the last row of recorded data
    last_row = ws.max_row

    # Names to count
    names = ['Kevdar', 'bryan', 'albert', 'Edmond', 'Unknown']

    # Insert COUNTIF formulas for each name
    for i, name in enumerate(names):
        ws.cell(row=last_row + 2 + i, column=1, value=f'=COUNTIF(A2:A{last_row}, "{name}")')  # Count in identity_cluster
        ws.cell(row=last_row + 2 + i, column=2, value=name)  # Name label
        ws.cell(row=last_row + 2 + i, column=3, value=f'=COUNTIF(C2:C{last_row}, "{name}")')  # Count in identity_facereco
    
    # sum total of count
    ws.cell(row=last_row + 2 + len(names), column=1, value=f'=SUM(A{last_row + 2}:A{last_row + 2 + len(names) - 1})')
    ws.cell(row=last_row + 2 + len(names), column=2, value=f'Total')
    ws.cell(row=last_row + 2 + len(names), column=3, value=f'=SUM(C{last_row + 2}:C{last_row + 2 + len(names) - 1})')
    
    # Save the updated file
    wb.save(file_name)
    print(f"Data successfully saved to {file_name}")