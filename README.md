# AI Face Swap Pipeline

A fast Python-based AI image replacement pipeline that automatically replaces faces in any input photo with faces from your reference dataset. This pipeline uses pre-trained models (no custom training required) to generate realistic face-swapped images.

## Features

- **Fast Face Swapping**: Uses InsightFace pre-trained models for quick face detection and swapping
- **Automatic Face Matching**: Automatically matches detected faces to your reference dataset
- **Face Enhancement**: Optional GFPGAN enhancement for better quality results
- **Batch Processing**: Process multiple images at once
- **Web UI**: Beautiful Streamlit-based interface for easy interaction
- **CLI Interface**: Command-line tools for automation and scripting
- **Dataset Management**: Easy-to-use tools for managing reference faces

## Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster processing)
- ~2GB disk space for models

## Installation

1. **Clone or navigate to the project directory**:
```bash
cd faceswap
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download the face swap model**:
   
   The `inswapper_128.onnx` model is required for face swapping. You have two options:

   **Option A: Automatic download** (may work on first use)
   ```bash
   python download_model.py
   ```
   
   **Option B: Manual download**
   1. Visit: https://huggingface.co/deepinsight/inswapper
   2. Download `inswapper_128.onnx`
   3. Place it in the `models/` directory

## Quick Start

### Option 1: Web UI (Recommended for Easy Use)

Launch the Streamlit web interface:

```bash
streamlit run ui.py
```

This will open a web browser with an intuitive interface where you can:
- Add reference faces by uploading images
- View and manage your dataset
- Swap faces in images with drag-and-drop
- Batch process multiple images
- Download results instantly

The UI includes:
- 🏠 **Home**: Overview and statistics
- ➕ **Add Reference Face**: Upload reference photos
- 👥 **Manage Dataset**: View all reference faces
- 🔄 **Face Swap**: Process single images
- 📦 **Batch Process**: Process multiple images

### Option 2: Command Line Interface

### 1. Add Reference Faces to Dataset

Add your reference photos (photos of the faces you want to use for replacement):

```bash
# Add a face with auto-generated ID (uses filename)
python main.py add-face path/to/your/photo.jpg

# Add a face with custom person ID
python main.py add-face path/to/your/photo.jpg --person-id "john_doe"
```

**Tips for reference photos:**
- Use clear, front-facing photos
- Face should be clearly visible
- Higher resolution images work better
- Add multiple photos of the same person for better matching

### 2. List Reference Faces

View all reference faces in your dataset:

```bash
python main.py list-faces
```

### 3. Swap Faces in an Image

**Automatic matching** (matches faces automatically):
```bash
python main.py swap path/to/input_image.jpg
```

**Use specific person ID**:
```bash
python main.py swap path/to/input_image.jpg --person-id "john_doe"
```

**Specify output path**:
```bash
python main.py swap input.jpg --output result.jpg --person-id "john_doe"
```

### 4. Batch Process Multiple Images

Process all images in a directory:

```bash
python main.py batch path/to/input_directory --output-dir path/to/output
```

With specific person ID:
```bash
python main.py batch input_dir/ --person-id "john_doe" --output-dir output_dir/
```

## Usage Examples

### Example 1: Simple Face Swap
```bash
# Add your reference face
python main.py add-face my_photo.jpg --person-id "me"

# Swap face in any photo
python main.py swap random_photo.jpg --person-id "me"
```

### Example 2: Automatic Matching (Multiple People)
```bash
# Add multiple reference faces
python main.py add-face person1.jpg --person-id "person1"
python main.py add-face person2.jpg --person-id "person2"

# Process image - will automatically match faces
python main.py swap group_photo.jpg
```

### Example 3: Batch Processing
```bash
# Process all images in a folder
python main.py batch photos/ --output-dir results/
```

## Project Structure

```
faceswap/
├── ui.py                  # Streamlit web UI
├── main.py                # Main CLI script
├── face_swap_pipeline.py  # Core face swap pipeline
├── dataset_manager.py     # Dataset management utilities
├── config.py              # Configuration settings
├── download_model.py      # Model download helper
├── example.py             # Example usage script
├── requirements.txt       # Python dependencies
├── dataset/               # Reference faces dataset (auto-created)
├── models/                # AI models (auto-created)
└── output/                # Output images (auto-created)
```

## Configuration

Edit `config.py` to customize settings:

- **Face Detection Threshold**: Minimum confidence for face detection
- **Face Swap Threshold**: Similarity threshold for matching faces (0.0-1.0)
- **GFPGAN Enhancement**: Enable/disable face enhancement
- **Max Faces**: Maximum number of faces to process per image
- **Device**: CPU or GPU processing

## How It Works

1. **Face Detection**: Uses InsightFace to detect faces in images
2. **Face Embedding**: Extracts face embeddings (128-dimensional vectors)
3. **Face Matching**: Compares embeddings to find best match in dataset (cosine similarity)
4. **Face Swapping**: Uses inswapper model to replace faces
5. **Enhancement**: Optional GFPGAN enhancement for improved quality
6. **Output**: Saves the final result

## Troubleshooting

### No faces detected
- Ensure the image contains clear, visible faces
- Try lowering `FACE_DETECTION_THRESHOLD` in `config.py`
- Check image quality and resolution

### Poor matching results
- Add more reference photos for better matching
- Ensure reference photos are clear and front-facing
- Adjust `FACE_SWAP_THRESHOLD` in `config.py`

### GPU not working
- Ensure CUDA and PyTorch are properly installed
- Check `nvidia-smi` to verify GPU availability
- The pipeline will automatically fall back to CPU

### Model download issues
- Manually download `inswapper_128.onnx` from HuggingFace
- Place it in the `models/` directory
- Verify file size is ~2GB

## Performance Tips

1. **Use GPU**: CUDA significantly speeds up processing
2. **Batch Processing**: Process multiple images together
3. **Quality Settings**: Balance between quality and speed in `config.py`
4. **Dataset Size**: Limit reference faces for faster matching

## License

This project uses the following open-source libraries:
- InsightFace (Apache 2.0)
- GFPGAN (Apache 2.0)
- OpenCV (BSD)

## Acknowledgments

- InsightFace by DeepInsight
- GFPGAN by Tencent ARC
- OpenCV community

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure models are downloaded correctly

---

**Note**: This tool is for educational and personal use. Always respect privacy and obtain consent when processing images of people.

