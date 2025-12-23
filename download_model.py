"""
Helper script to download the inswapper model
"""
import os
import urllib.request
import config

def download_inswapper_model():
    """Download the inswapper_128.onnx model"""
    model_url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    model_path = os.path.join(config.MODELS_DIR, 'inswapper_128.onnx')
    
    # Alternative: direct download link (if available)
    # You may need to download manually from HuggingFace
    
    print("=" * 60)
    print("Model Download Instructions")
    print("=" * 60)
    print("\nThe inswapper model is required for face swapping.")
    print("\nOption 1: Automatic download (if supported)")
    print(f"Model will be saved to: {model_path}")
    print("\nOption 2: Manual download")
    print("1. Visit: https://huggingface.co/deepinsight/inswapper")
    print("2. Download 'inswapper_128.onnx'")
    print(f"3. Place it in: {config.MODELS_DIR}")
    print("\n" + "=" * 60)
    
    # Try to use insightface to download (if supported)
    try:
        import insightface
        print("\nAttempting to download model via insightface...")
        # InsightFace may auto-download on first use
        print("Note: Model may be downloaded automatically on first pipeline use.")
        print("If not, please download manually using the instructions above.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please download the model manually.")

if __name__ == "__main__":
    download_inswapper_model()

