"""
Main CLI script for FaceSwap pipeline
"""
import argparse
import os
import sys
from pathlib import Path
import config
from dataset_manager import DatasetManager
from face_swap_pipeline import FaceSwapPipeline

def add_face(args):
    """Add a reference face to the dataset"""
    manager = DatasetManager()
    success = manager.add_reference_face(args.image, args.person_id)
    if success:
        print(f"✓ Successfully added reference face")
        if args.person_id:
            print(f"  Person ID: {args.person_id}")
        else:
            print(f"  Person ID: {Path(args.image).stem}")
    else:
        print("✗ Failed to add reference face")
        sys.exit(1)

def list_faces(args):
    """List all persons in the dataset"""
    manager = DatasetManager()
    persons = manager.list_persons()
    
    if not persons:
        print("No reference faces in dataset.")
        print(f"Add faces using: python main.py add-face <image_path>")
        return
    
    print(f"\nFound {len(persons)} person(s) in dataset:\n")
    for i, person_id in enumerate(persons, 1):
        ref_face = manager.get_reference_face(person_id)
        if ref_face:
            print(f"{i}. {person_id}")
            print(f"   Reference: {ref_face['face_info']['reference_image']}")

def swap_face(args):
    """Swap faces in an image"""
    if not os.path.exists(args.input):
        print(f"Error: Input image not found: {args.input}")
        sys.exit(1)
    
    if args.person_id:
        manager = DatasetManager()
        if manager.get_reference_face(args.person_id) is None:
            print(f"Error: Person '{args.person_id}' not found in dataset.")
            print(f"Available persons: {', '.join(manager.list_persons())}")
            sys.exit(1)
    
    print("Initializing face swap pipeline...")
    pipeline = FaceSwapPipeline()
    
    print(f"\nProcessing image: {args.input}")
    if args.person_id:
        print(f"Using person ID: {args.person_id}")
    
    try:
        output_path = pipeline.process_image(
            input_path=args.input,
            person_id=args.person_id,
            output_path=args.output,
            auto_match=not args.person_id or args.auto_match
        )
        print(f"\n✓ Success! Output saved to: {output_path}")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def batch_process(args):
    """Process multiple images"""
    input_dir = args.input_dir
    output_dir = args.output_dir or os.path.join(config.OUTPUT_DIR, "batch")
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_files = [
        f for f in os.listdir(input_dir)
        if Path(f).suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        sys.exit(1)
    
    print(f"Found {len(image_files)} image(s) to process")
    
    if args.person_id:
        manager = DatasetManager()
        if manager.get_reference_face(args.person_id) is None:
            print(f"Error: Person '{args.person_id}' not found in dataset.")
            sys.exit(1)
    
    print("\nInitializing face swap pipeline...")
    pipeline = FaceSwapPipeline()
    
    success_count = 0
    for i, image_file in enumerate(image_files, 1):
        input_path = os.path.join(input_dir, image_file)
        output_path = os.path.join(output_dir, f"{Path(image_file).stem}_swapped.jpg")
        
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file}")
        
        try:
            pipeline.process_image(
                input_path=input_path,
                person_id=args.person_id,
                output_path=output_path,
                auto_match=not args.person_id or args.auto_match
            )
            success_count += 1
        except Exception as e:
            print(f"  ✗ Error: {e}")
            continue
    
    print(f"\n✓ Processed {success_count}/{len(image_files)} images successfully")
    print(f"Output directory: {output_dir}")

def main():
    parser = argparse.ArgumentParser(
        description="AI Face Swap Pipeline - Replace faces in images using your dataset"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Add face command
    add_parser = subparsers.add_parser('add-face', help='Add a reference face to dataset')
    add_parser.add_argument('image', help='Path to image containing reference face')
    add_parser.add_argument('--person-id', help='Person identifier (defaults to filename)')
    add_parser.set_defaults(func=add_face)
    
    # List faces command
    list_parser = subparsers.add_parser('list-faces', help='List all reference faces in dataset')
    list_parser.set_defaults(func=list_faces)
    
    # Swap face command
    swap_parser = subparsers.add_parser('swap', help='Swap faces in an image')
    swap_parser.add_argument('input', help='Path to input image')
    swap_parser.add_argument('--person-id', help='Specific person ID to use (optional)')
    swap_parser.add_argument('--output', '-o', help='Output path (auto-generated if not specified)')
    swap_parser.add_argument('--auto-match', action='store_true', default=True,
                           help='Automatically match faces to dataset (default: True)')
    swap_parser.set_defaults(func=swap_face)
    
    # Batch process command
    batch_parser = subparsers.add_parser('batch', help='Process multiple images')
    batch_parser.add_argument('input_dir', help='Directory containing input images')
    batch_parser.add_argument('--output-dir', help='Output directory (default: output/batch)')
    batch_parser.add_argument('--person-id', help='Specific person ID to use for all images')
    batch_parser.add_argument('--auto-match', action='store_true', default=True,
                            help='Automatically match faces to dataset (default: True)')
    batch_parser.set_defaults(func=batch_process)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)

if __name__ == "__main__":
    main()

