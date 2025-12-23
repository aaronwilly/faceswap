"""
Configuration file for FaceSwap pipeline
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create directories if they don't exist
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Model settings
INSIGHTFACE_MODEL_NAME = "buffalo_l"  # Options: buffalo_l, buffalo_m, buffalo_s
GFPGAN_MODEL_PATH = None  # Will be auto-downloaded if None

# Face detection settings
FACE_DETECTION_THRESHOLD = 0.5
FACE_SIZE_THRESHOLD = 64  # Minimum face size in pixels

# Face swap settings
FACE_SWAP_THRESHOLD = 0.6  # Similarity threshold for face matching
BLEND_RATIO = 0.8  # Blend ratio for seamless integration (0.0-1.0)
SEAMLESS_CLONE = True  # Use seamless cloning for better blending

# Enhancement settings
USE_GFPGAN = True  # Enable GFPGAN face enhancement
GFPGAN_WEIGHT = 0.5  # Enhancement strength (0.0-1.0)

# Processing settings
MAX_FACES = 10  # Maximum number of faces to process per image
DEVICE = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu"  # Use GPU if available

