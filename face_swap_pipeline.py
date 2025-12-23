"""
Face Swap Pipeline using InsightFace
"""
import cv2
import numpy as np
from typing import Optional, Tuple, List
import insightface
from insightface.app import FaceAnalysis
from insightface.model_zoo import model_zoo
import os
import config
from dataset_manager import DatasetManager

class FaceSwapPipeline:
    """Main pipeline for face swapping"""
    
    def __init__(self):
        # Initialize face analysis
        self.app = FaceAnalysis(name=config.INSIGHTFACE_MODEL_NAME, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        
        # Initialize face swap model (using inswapper)
        # Try multiple possible model paths
        model_paths = [
            os.path.join(config.MODELS_DIR, 'inswapper_128.onnx'),
            os.path.join(os.path.expanduser('~'), '.insightface', 'models', 'inswapper_128.onnx'),
            'inswapper_128.onnx'  # Try current directory
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path is None:
            # Try to download or use insightface's default location
            try:
                # InsightFace may have the model in its cache
                model_path = os.path.join(config.MODELS_DIR, 'inswapper_128.onnx')
                print("Initializing face swap model...")
                print("Note: If model not found, please download inswapper_128.onnx from:")
                print("https://huggingface.co/deepinsight/inswapper")
                print(f"Place it in: {config.MODELS_DIR}")
                
                # Try to load - may auto-download or use cached version
                self.swapper = insightface.model_zoo.get_model(model_path, download=True, download_zip=True)
            except Exception as e:
                print(f"\nError loading face swap model: {e}")
                print("\nPlease download inswapper_128.onnx manually:")
                print("1. Visit: https://huggingface.co/deepinsight/inswapper")
                print("2. Download 'inswapper_128.onnx'")
                print(f"3. Place it in: {config.MODELS_DIR}")
                raise FileNotFoundError(f"Face swap model not found. Please download manually.")
        else:
            print(f"Loading face swap model from: {model_path}")
            self.swapper = insightface.model_zoo.get_model(model_path)
        
        # Initialize dataset manager
        self.dataset_manager = DatasetManager()
        
        # Initialize GFPGAN for enhancement (if enabled)
        self.enhancer = None
        if config.USE_GFPGAN:
            try:
                from gfpgan import GFPGANer
                self.enhancer = GFPGANer(
                    model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
                    upscale=1,
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None
                )
            except Exception as e:
                print(f"Warning: GFPGAN initialization failed: {e}")
                print("Continuing without face enhancement...")
                self.enhancer = None
    
    def detect_faces(self, img: np.ndarray) -> List:
        """Detect faces in an image"""
        faces = self.app.get(img)
        return faces
    
    def swap_face(
        self,
        source_img: np.ndarray,
        target_img: np.ndarray,
        source_face: Optional[object] = None,
        target_face: Optional[object] = None,
        enhance: bool = True
    ) -> np.ndarray:
        """
        Swap face from source to target image
        
        Args:
            source_img: Source image (reference face)
            target_img: Target image (where face will be replaced)
            source_face: Pre-detected source face (optional)
            target_face: Pre-detected target face (optional)
            enhance: Whether to apply GFPGAN enhancement
            
        Returns:
            Result image with swapped face
        """
        # Detect faces if not provided
        if source_face is None:
            source_faces = self.detect_faces(source_img)
            if not source_faces:
                raise ValueError("No face detected in source image")
            source_face = source_faces[0]
        
        if target_face is None:
            target_faces = self.detect_faces(target_img)
            if not target_faces:
                raise ValueError("No face detected in target image")
            target_face = target_faces[0]
        
        # Perform face swap using inswapper
        # The swapper model expects numpy arrays for faces
        result_img = self.swapper.get(target_img, target_face, source_face, paste_back=True)
        
        # Apply enhancement if enabled
        if enhance and self.enhancer is not None:
            try:
                # GFPGAN expects RGB, but we have BGR
                result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                _, _, result_rgb = self.enhancer.enhance(
                    result_rgb,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True,
                    weight=config.GFPGAN_WEIGHT
                )
                result_img = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"Enhancement failed: {e}")
        
        return result_img
    
    def process_image(
        self,
        input_path: str,
        person_id: Optional[str] = None,
        output_path: Optional[str] = None,
        auto_match: bool = True
    ) -> str:
        """
        Process an image by replacing faces with reference faces from dataset
        
        Args:
            input_path: Path to input image
            person_id: Specific person ID to use (if None, auto-matches faces)
            output_path: Path to save output (auto-generated if None)
            auto_match: If True, automatically matches detected faces to dataset
            
        Returns:
            Path to saved output image
        """
        # Read input image
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Failed to read image: {input_path}")
        
        # Detect faces
        faces = self.detect_faces(img)
        if not faces:
            print(f"No faces detected in {input_path}")
            return input_path
        
        print(f"Detected {len(faces)} face(s) in image")
        
        # Limit number of faces to process
        faces = faces[:config.MAX_FACES]
        
        result_img = img.copy()
        
        # Process each face
        for i, face in enumerate(faces):
            try:
                # Find matching reference face
                if person_id:
                    ref_face_data = self.dataset_manager.get_reference_face(person_id)
                    if ref_face_data is None:
                        print(f"Warning: Person '{person_id}' not found in dataset. Skipping face {i+1}.")
                        continue
                    match_person_id = person_id
                elif auto_match:
                    match_result = self.dataset_manager.find_best_match(face.embedding)
                    if match_result is None:
                        print(f"No matching face found in dataset for face {i+1}. Skipping.")
                        continue
                    match_person_id, similarity = match_result
                    print(f"Face {i+1}: Matched to '{match_person_id}' (similarity: {similarity:.3f})")
                    ref_face_data = self.dataset_manager.get_reference_face(match_person_id)
                else:
                    print(f"Auto-match disabled and no person_id provided. Skipping face {i+1}.")
                    continue
                
                # Load reference image
                ref_image_path = ref_face_data["face_info"]["reference_image"]
                if not os.path.exists(ref_image_path):
                    print(f"Reference image not found: {ref_image_path}")
                    continue
                
                ref_img = cv2.imread(ref_image_path)
                ref_faces = self.detect_faces(ref_img)
                if not ref_faces:
                    print(f"No face detected in reference image: {ref_image_path}")
                    continue
                
                ref_face = ref_faces[0]
                
                # Perform face swap
                result_img = self.swap_face(
                    source_img=ref_img,
                    target_img=result_img,
                    source_face=ref_face,
                    target_face=face,
                    enhance=config.USE_GFPGAN
                )
                
            except Exception as e:
                print(f"Error processing face {i+1}: {e}")
                continue
        
        # Generate output path
        if output_path is None:
            input_name = os.path.splitext(os.path.basename(input_path))[0]
            output_path = os.path.join(config.OUTPUT_DIR, f"{input_name}_swapped.jpg")
        
        # Save result
        cv2.imwrite(output_path, result_img)
        print(f"Saved result to: {output_path}")
        
        return output_path

