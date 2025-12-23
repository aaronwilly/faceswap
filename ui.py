"""
Streamlit Web UI for FaceSwap Pipeline
"""
import streamlit as st
import os
import cv2
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path
import config
from dataset_manager import DatasetManager
from face_swap_pipeline import FaceSwapPipeline

# Page configuration
st.set_page_config(
    page_title="AI Face Swap Pipeline",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
    }
    .success-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'dataset_manager' not in st.session_state:
    st.session_state.dataset_manager = None
if 'processing' not in st.session_state:
    st.session_state.processing = False

@st.cache_resource
def load_pipeline():
    """Load the face swap pipeline (cached)"""
    try:
        return FaceSwapPipeline()
    except Exception as e:
        st.error(f"Error loading pipeline: {e}")
        return None

@st.cache_resource
def load_dataset_manager():
    """Load dataset manager (cached)"""
    return DatasetManager()

def initialize_components():
    """Initialize pipeline and dataset manager"""
    if st.session_state.pipeline is None:
        with st.spinner("Loading face swap pipeline... This may take a moment..."):
            st.session_state.pipeline = load_pipeline()
    
    if st.session_state.dataset_manager is None:
        st.session_state.dataset_manager = load_dataset_manager()

def pil_to_cv2(pil_image):
    """Convert PIL image to OpenCV format"""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_image):
    """Convert OpenCV image to PIL format"""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))

def main():
    # Header
    st.markdown('<div class="main-header">🔄 AI Face Swap Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Replace faces in images with your reference dataset</div>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose a page",
        ["🏠 Home", "➕ Add Reference Face", "👥 Manage Dataset", "🔄 Face Swap", "📦 Batch Process"]
    )
    
    # Initialize components
    initialize_components()
    
    if st.session_state.pipeline is None:
        st.error("⚠️ Pipeline failed to load. Please check your installation and model files.")
        st.info("""
        **Troubleshooting:**
        1. Ensure all dependencies are installed: `pip install -r requirements.txt`
        2. Download the inswapper model: `inswapper_128.onnx` from HuggingFace
        3. Place it in the `models/` directory
        """)
        return
    
    # Route to appropriate page
    if page == "🏠 Home":
        show_home()
    elif page == "➕ Add Reference Face":
        show_add_reference()
    elif page == "👥 Manage Dataset":
        show_manage_dataset()
    elif page == "🔄 Face Swap":
        show_face_swap()
    elif page == "📦 Batch Process":
        show_batch_process()

def show_home():
    """Home page with overview and instructions"""
    st.header("Welcome to Face Swap Pipeline")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Reference Faces", len(st.session_state.dataset_manager.list_persons()))
    
    with col2:
        st.metric("Models Loaded", "✓" if st.session_state.pipeline else "✗")
    
    with col3:
        output_count = len([f for f in os.listdir(config.OUTPUT_DIR) if f.endswith(('.jpg', '.png'))]) if os.path.exists(config.OUTPUT_DIR) else 0
        st.metric("Processed Images", output_count)
    
    st.markdown("---")
    
    st.subheader("Quick Start Guide")
    
    st.markdown("""
    ### Step 1: Add Reference Faces
    Navigate to **➕ Add Reference Face** to upload photos of the faces you want to use for replacement.
    
    ### Step 2: Swap Faces
    Go to **🔄 Face Swap** to upload an image and replace faces automatically or with a specific person.
    
    ### Step 3: View Results
    Results are displayed immediately and saved to the `output/` directory.
    """)
    
    st.markdown("---")
    
    st.subheader("Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ✅ **Automatic Face Matching**
        - Automatically matches detected faces to your dataset
        
        ✅ **High Quality Results**
        - Uses state-of-the-art InsightFace models
        - Optional GFPGAN enhancement
        """)
    
    with col2:
        st.markdown("""
        ✅ **Easy to Use**
        - Simple web interface
        - Drag and drop image uploads
        
        ✅ **Batch Processing**
        - Process multiple images at once
        """)

def show_add_reference():
    """Page for adding reference faces"""
    st.header("➕ Add Reference Face to Dataset")
    
    st.info("Upload a clear photo of a face. The system will automatically detect and extract the face for use in swapping.")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a clear, front-facing photo"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Person ID input
        person_id = st.text_input(
            "Person ID (optional)",
            value=Path(uploaded_file.name).stem,
            help="Identifier for this person (defaults to filename)"
        )
        
        if st.button("Add to Dataset", type="primary"):
            if not person_id:
                st.error("Please provide a person ID")
                return
            
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                with st.spinner("Processing face..."):
                    success = st.session_state.dataset_manager.add_reference_face(tmp_path, person_id)
                
                if success:
                    st.success(f"✅ Successfully added reference face for '{person_id}'!")
                    st.balloons()
                    # Clear cache to refresh dataset list
                    st.cache_resource.clear()
                    st.session_state.dataset_manager = load_dataset_manager()
                else:
                    st.error("❌ Failed to add reference face. Make sure the image contains a clear face.")
            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

def show_manage_dataset():
    """Page for managing the dataset"""
    st.header("👥 Manage Reference Dataset")
    
    persons = st.session_state.dataset_manager.list_persons()
    
    if not persons:
        st.warning("No reference faces in dataset. Add some using the '➕ Add Reference Face' page.")
        return
    
    st.success(f"Found {len(persons)} reference face(s) in dataset")
    
    # Display all reference faces
    cols = st.columns(min(3, len(persons)))
    
    for idx, person_id in enumerate(persons):
        col = cols[idx % 3]
        
        with col:
            try:
                ref_face = st.session_state.dataset_manager.get_reference_face(person_id)
                if ref_face and os.path.exists(ref_face['face_info']['reference_image']):
                    img_path = ref_face['face_info']['reference_image']
                    img = Image.open(img_path)
                    st.image(img, caption=person_id, use_container_width=True)
                    
                    # Show face info
                    with st.expander(f"Details: {person_id}"):
                        st.json({
                            "Person ID": person_id,
                            "Reference Image": ref_face['face_info']['reference_image'],
                            "Embedding": "✓ Loaded"
                        })
            except Exception as e:
                st.error(f"Error loading {person_id}: {e}")

def show_face_swap():
    """Page for face swapping"""
    st.header("🔄 Face Swap")
    
    # Get list of persons for selection
    persons = st.session_state.dataset_manager.list_persons()
    
    # Upload input image
    uploaded_file = st.file_uploader(
        "Upload an image to process",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload an image containing faces to replace"
    )
    
    if uploaded_file is not None:
        # Display input image (resized to 512x512 for display)
        input_image = Image.open(uploaded_file)
        input_image_display = input_image.resize((512, 512), Image.Resampling.LANCZOS)
        st.image(input_image_display, caption="Input Image", width=512)
        
        # Options
        col1, col2 = st.columns(2)
        
        with col1:
            swap_mode = st.radio(
                "Swap Mode",
                ["Auto Match", "Specific Person"],
                help="Auto Match: Automatically matches faces to dataset\nSpecific Person: Uses a selected person ID"
            )
        
        with col2:
            enable_enhancement = st.checkbox(
                "Enable Face Enhancement",
                value=config.USE_GFPGAN,
                help="Apply GFPGAN enhancement for better quality"
            )
        
        # Person selection (if specific person mode)
        selected_person = None
        if swap_mode == "Specific Person":
            if not persons:
                st.warning("No reference faces in dataset. Please add some first.")
                return
            
            selected_person = st.selectbox(
                "Select Person",
                persons,
                help="Choose which person's face to use for replacement"
            )
        
        # Process button
        if st.button("🔄 Swap Faces", type="primary"):
            if swap_mode == "Specific Person" and not selected_person:
                st.error("Please select a person")
                return
            
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                with st.spinner("Processing... This may take a moment..."):
                    # Temporarily disable enhancement if needed
                    original_enhance = config.USE_GFPGAN
                    config.USE_GFPGAN = enable_enhancement
                    
                    output_path = st.session_state.pipeline.process_image(
                        input_path=tmp_path,
                        person_id=selected_person if swap_mode == "Specific Person" else None,
                        output_path=None,
                        auto_match=(swap_mode == "Auto Match")
                    )
                    
                    config.USE_GFPGAN = original_enhance
                
                # Display result (resized to 512x512 for display)
                result_image = Image.open(output_path)
                result_image_display = result_image.resize((512, 512), Image.Resampling.LANCZOS)
                
                st.success("✅ Face swap completed!")
                st.image(result_image_display, caption="Result", width=512)
                
                # Download button
                with open(output_path, "rb") as file:
                    st.download_button(
                        label="📥 Download Result",
                        data=file,
                        file_name=f"swapped_{uploaded_file.name}",
                        mime="image/jpeg"
                    )
                
            except Exception as e:
                st.error(f"Error processing image: {e}")
                import traceback
                st.code(traceback.format_exc())
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

def show_batch_process():
    """Page for batch processing"""
    st.header("📦 Batch Process Images")
    
    st.info("Upload multiple images to process them all at once.")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        accept_multiple_files=True,
        help="Select multiple images to process"
    )
    
    if uploaded_files:
        st.write(f"Selected {len(uploaded_files)} image(s)")
        
        # Options
        col1, col2 = st.columns(2)
        
        with col1:
            swap_mode = st.radio(
                "Swap Mode",
                ["Auto Match", "Specific Person"],
                key="batch_mode"
            )
        
        with col2:
            enable_enhancement = st.checkbox(
                "Enable Face Enhancement",
                value=config.USE_GFPGAN,
                key="batch_enhance"
            )
        
        persons = st.session_state.dataset_manager.list_persons()
        selected_person = None
        if swap_mode == "Specific Person":
            if not persons:
                st.warning("No reference faces in dataset. Please add some first.")
                return
            selected_person = st.selectbox(
                "Select Person",
                persons,
                key="batch_person"
            )
        
        if st.button("🚀 Process All Images", type="primary"):
            if swap_mode == "Specific Person" and not selected_person:
                st.error("Please select a person")
                return
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            results = []
            
            # Save uploaded files temporarily
            tmp_paths = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_paths.append((tmp_file.name, uploaded_file.name))
            
            try:
                original_enhance = config.USE_GFPGAN
                config.USE_GFPGAN = enable_enhancement
                
                for idx, (tmp_path, original_name) in enumerate(tmp_paths):
                    status_text.text(f"Processing {idx + 1}/{len(tmp_paths)}: {original_name}")
                    
                    try:
                        output_path = st.session_state.pipeline.process_image(
                            input_path=tmp_path,
                            person_id=selected_person if swap_mode == "Specific Person" else None,
                            output_path=None,
                            auto_match=(swap_mode == "Auto Match")
                        )
                        results.append((original_name, output_path, True))
                    except Exception as e:
                        results.append((original_name, None, False, str(e)))
                    
                    progress_bar.progress((idx + 1) / len(tmp_paths))
                
                config.USE_GFPGAN = original_enhance
                
                # Show results
                status_text.text("Processing complete!")
                st.success(f"✅ Processed {len([r for r in results if r[2]])}/{len(results)} images successfully")
                
                # Display results
                st.subheader("Results")
                for result_idx, (original_name, output_path, success, *error) in enumerate(results):
                    with st.expander(f"{'✅' if success else '❌'} {original_name}"):
                        if success and output_path:
                            result_img = Image.open(output_path)
                            st.image(result_img, caption=f"Result: {original_name}", use_container_width=True)
                            
                            with open(output_path, "rb") as file:
                                st.download_button(
                                    label=f"📥 Download {original_name}",
                                    data=file,
                                    file_name=f"swapped_{original_name}",
                                    mime="image/jpeg",
                                    key=f"download_batch_{result_idx}_{original_name}"
                                )
                        else:
                            st.error(f"Failed to process: {error[0] if error else 'Unknown error'}")
                
            except Exception as e:
                st.error(f"Batch processing error: {e}")
            finally:
                # Clean up temp files
                for tmp_path, _ in tmp_paths:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

if __name__ == "__main__":
    main()

