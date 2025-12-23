"""
Dataset Manager for storing and managing reference faces
"""
import os
import cv2
import numpy as np
from typing import List, Tuple, Optional
import insightface
from insightface.app import FaceAnalysis
import pickle
import json
from pathlib import Path
import config

class DatasetManager:
    """Manages the dataset of reference faces for face swapping"""
    
    def __init__(self, dataset_dir: str = None):
        self.dataset_dir = dataset_dir or config.DATASET_DIR
        os.makedirs(self.dataset_dir, exist_ok=True)
        
        # Initialize face analysis
        self.app = FaceAnalysis(name=config.INSIGHTFACE_MODEL_NAME, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        
        # Face embeddings cache
        self.embeddings_cache = {}
        self.cache_file = os.path.join(self.dataset_dir, "embeddings_cache.pkl")
        self._load_cache()
    
    def _load_cache(self):
        """Load cached face embeddings"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    self.embeddings_cache = pickle.load(f)
                print(f"Loaded {len(self.embeddings_cache)} cached face embeddings")
            except Exception as e:
                print(f"Error loading cache: {e}")
                self.embeddings_cache = {}
    
    def _save_cache(self):
        """Save face embeddings cache"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.embeddings_cache, f)
        except Exception as e:
            print(f"Error saving cache: {e}")
    
    def add_reference_face(self, image_path: str, person_id: str = None) -> bool:
        """
        Add a reference face to the dataset
        
        Args:
            image_path: Path to the image containing the reference face
            person_id: Optional identifier for the person (defaults to filename)
            
        Returns:
            True if face was successfully added
        """
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return False
        
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Failed to read image: {image_path}")
            return False
        
        # Detect faces
        faces = self.app.get(img)
        if len(faces) == 0:
            print(f"No faces detected in {image_path}")
            return False
        
        # Use the largest face (most likely the main subject)
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        
        # Generate person ID if not provided
        if person_id is None:
            person_id = Path(image_path).stem
        
        # Create person directory
        person_dir = os.path.join(self.dataset_dir, person_id)
        os.makedirs(person_dir, exist_ok=True)
        
        # Save reference image
        ref_image_path = os.path.join(person_dir, "reference.jpg")
        cv2.imwrite(ref_image_path, img)
        
        # Extract and save face embedding
        embedding = face.embedding
        embedding_path = os.path.join(person_dir, "embedding.npy")
        np.save(embedding_path, embedding)
        
        # Save face info
        face_info = {
            "bbox": face.bbox.tolist(),
            "kps": face.kps.tolist() if hasattr(face, 'kps') else None,
            "gender": int(face.gender) if hasattr(face, 'gender') else None,
            "age": int(face.age) if hasattr(face, 'age') else None,
            "embedding_path": embedding_path,
            "reference_image": ref_image_path
        }
        
        info_path = os.path.join(person_dir, "face_info.json")
        with open(info_path, 'w') as f:
            json.dump(face_info, f, indent=2)
        
        # Update cache
        cache_key = person_id
        self.embeddings_cache[cache_key] = {
            "embedding": embedding,
            "person_id": person_id,
            "face_info": face_info
        }
        
        self._save_cache()
        print(f"Added reference face for '{person_id}' from {image_path}")
        return True
    
    def get_reference_face(self, person_id: str) -> Optional[dict]:
        """
        Get reference face data for a person
        
        Args:
            person_id: Identifier of the person
            
        Returns:
            Dictionary with embedding and face info, or None if not found
        """
        # Check cache first
        if person_id in self.embeddings_cache:
            return self.embeddings_cache[person_id]
        
        # Load from disk
        person_dir = os.path.join(self.dataset_dir, person_id)
        if not os.path.exists(person_dir):
            return None
        
        embedding_path = os.path.join(person_dir, "embedding.npy")
        info_path = os.path.join(person_dir, "face_info.json")
        
        if not os.path.exists(embedding_path) or not os.path.exists(info_path):
            return None
        
        try:
            embedding = np.load(embedding_path)
            with open(info_path, 'r') as f:
                face_info = json.load(f)
            
            result = {
                "embedding": embedding,
                "person_id": person_id,
                "face_info": face_info
            }
            
            # Update cache
            self.embeddings_cache[person_id] = result
            return result
        except Exception as e:
            print(f"Error loading reference face for {person_id}: {e}")
            return None
    
    def list_persons(self) -> List[str]:
        """List all person IDs in the dataset"""
        persons = []
        if os.path.exists(self.dataset_dir):
            for item in os.listdir(self.dataset_dir):
                item_path = os.path.join(self.dataset_dir, item)
                if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "embedding.npy")):
                    persons.append(item)
        return persons
    
    def find_best_match(self, embedding: np.ndarray, threshold: float = None) -> Optional[Tuple[str, float]]:
        """
        Find the best matching person in the dataset based on face embedding
        
        Args:
            embedding: Face embedding to match
            threshold: Similarity threshold (uses config default if None)
            
        Returns:
            Tuple of (person_id, similarity_score) or None if no match found
        """
        threshold = threshold or config.FACE_SWAP_THRESHOLD
        
        best_match = None
        best_score = 0.0
        
        persons = self.list_persons()
        if not persons:
            return None
        
        # Normalize input embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        for person_id in persons:
            ref_face = self.get_reference_face(person_id)
            if ref_face is None:
                continue
            
            ref_embedding = ref_face["embedding"]
            ref_embedding = ref_embedding / np.linalg.norm(ref_embedding)
            
            # Calculate cosine similarity
            similarity = np.dot(embedding, ref_embedding)
            
            if similarity > best_score:
                best_score = similarity
                best_match = person_id
        
        if best_score >= threshold:
            return (best_match, best_score)
        
        return None

