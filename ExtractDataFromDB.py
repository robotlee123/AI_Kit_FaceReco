'''Extracting data from the database'''
import numpy as np
import lancedb
from lancedb.pydantic import LanceModel, Vector
from typing import List, Dict, Any
import logging
from pathlib import Path

# Configure logging for better output control
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class FaceRecognitionSchema(LanceModel):
    id: str  # Unique identifier for each entry
    vector: Vector(512)  # Face embeddings, fixed size of 512
    entity_name: str  # Name of the entity

def get_all_encodings(tbl: Any) -> List[Dict[str, Any]]:
    """
    Retrieves all face encodings and their associated entity names from the database.

    Args:
        tbl (Any): The LanceDB table object.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries containing entity names and their corresponding face encodings.
    """
    try:
        # Convert table to a Pandas DataFrame
        df = tbl.to_pandas()
        
        # Extract entity names and vectors
        encodings = [
            {"entity_name": row["entity_name"], "vector": np.array(row["vector"], dtype=np.float32)}
            for _, row in df.iterrows()
        ]
        return encodings
    except Exception as e:
        logging.error(f"Error fetching encodings: {e}", exc_info=True)
        return []


# Database and table setup
uri = ".temp/face_database"# LOCATION OF DATABASE
table_name = "face"

# Connect to the database
db = lancedb.connect(uri=uri)

# Initialize the table
if table_name not in db.table_names():
    tbl = db.create_table(table_name, schema=FaceRecognitionSchema)
else:
    tbl = db.open_table(table_name)
    schema_fields = [field.name for field in tbl.schema]
    if schema_fields != list(FaceRecognitionSchema.model_fields.keys()):
        raise RuntimeError(f"Table {table_name} has a different schema.")
    
all_encodings = get_all_encodings(tbl)
for entry in all_encodings:
    print(f"Entity: {entry['entity_name']}, Encoding: {entry['vector']}")

