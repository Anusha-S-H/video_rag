import lancedb
from utils import load_json_file
from MultimodalEmbeddings import MultimodalEmbeddings
from multimodal_lancedb import MultimodalLanceDB
import pandas as pd

# -----------------------------------
# LANCEDB CONFIG
# -----------------------------------

LANCEDB_HOST_FILE = "lancedb"
TBL_NAME = "test_tbl_1"

# Connect to LanceDB
db = lancedb.connect(LANCEDB_HOST_FILE)

# -----------------------------------
# LOAD METADATA
# -----------------------------------

vid1_metadata_path = "Data/metadatas.json"

vid1_metadata = load_json_file(vid1_metadata_path)

# -----------------------------------
# EXTRACT TRANSCRIPTS + IMAGE PATHS
# -----------------------------------

vid1_trans = [vid["transcript"] for vid in vid1_metadata]
vid1_img_path = [vid["extracted_frame_path"] for vid in vid1_metadata]

# -----------------------------------
# TRANSCRIPT WINDOWING
# -----------------------------------

n = 6

updated_vid1_trans = [
    ' '.join(
        vid1_trans[i - int(n / 2): i + int(n / 2)]
    ) if i - int(n / 2) >= 0 else
    ' '.join(
        vid1_trans[0: i + int(n / 2)]
    )
    for i in range(len(vid1_trans))
]

# -----------------------------------
# UPDATE METADATA
# -----------------------------------

for i in range(len(updated_vid1_trans)):
    vid1_metadata[i]["transcript"] = updated_vid1_trans[i]

# -----------------------------------
# SAFE DEBUG PRINTS
# -----------------------------------

if len(vid1_trans) > 0:
    print("Transcript example before update:")
    print(vid1_trans[0])

print()

if len(updated_vid1_trans) > 0:
    print("Transcript example after update:")
    print(updated_vid1_trans[0])

# -----------------------------------
# INITIALIZE EMBEDDING MODEL
# -----------------------------------

print("\nLoading embedding model...")

embedder = MultimodalEmbeddings()

# -----------------------------------
# CREATE VECTOR DATABASE
# -----------------------------------

print("\nCreating LanceDB vector store...")

_ = MultimodalLanceDB.from_text_image_pairs(
    texts=updated_vid1_trans,
    image_paths=vid1_img_path,
    embedding=embedder,
    metadatas=vid1_metadata,
    connection=db,
    table_name=TBL_NAME,
    mode="overwrite",
)

# -----------------------------------
# VERIFY TABLE
# -----------------------------------

tbl = db.open_table(TBL_NAME)

print(f"\nThere are {tbl.to_pandas().shape[0]} rows in the table")

print("\nSample entries:")
print(tbl.to_pandas()[["text", "image_path"]].head(5))

print("\nVector DB creation completed successfully!")