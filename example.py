"""
Simple example script demonstrating how to use the FaceSwap pipeline programmatically
"""
from face_swap_pipeline import FaceSwapPipeline
from dataset_manager import DatasetManager
import config

def example_usage():
    """Example of using the pipeline programmatically"""
    
    print("FaceSwap Pipeline - Example Usage\n")
    print("=" * 50)
    
    # Step 1: Initialize dataset manager
    print("\n1. Initializing dataset manager...")
    manager = DatasetManager()
    
    # Step 2: Add a reference face
    print("\n2. Adding reference face...")
    # Uncomment and provide a path to your reference image
    # manager.add_reference_face("path/to/reference_photo.jpg", person_id="my_face")
    
    # Step 3: List all reference faces
    print("\n3. Listing reference faces...")
    persons = manager.list_persons()
    if persons:
        print(f"Found {len(persons)} reference face(s):")
        for person in persons:
            print(f"  - {person}")
    else:
        print("No reference faces found. Add some using:")
        print('  manager.add_reference_face("path/to/photo.jpg", person_id="person1")')
    
    # Step 4: Initialize pipeline
    print("\n4. Initializing face swap pipeline...")
    pipeline = FaceSwapPipeline()
    
    # Step 5: Process an image
    print("\n5. Processing image...")
    # Uncomment and provide paths
    # output_path = pipeline.process_image(
    #     input_path="path/to/input_image.jpg",
    #     person_id="my_face",  # Optional: specify person, or use auto_match=True
    #     output_path="output/result.jpg"
    # )
    # print(f"Result saved to: {output_path}")
    
    print("\n" + "=" * 50)
    print("\nExample complete!")
    print("\nTo use this pipeline:")
    print("1. Add reference faces: python main.py add-face <image>")
    print("2. Swap faces: python main.py swap <input_image>")
    print("\nOr use the CLI for easier interaction!")

if __name__ == "__main__":
    example_usage()

