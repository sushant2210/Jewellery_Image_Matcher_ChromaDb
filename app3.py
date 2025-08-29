import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import difflib
import chromadb

# Import your extractor class
from extract1 import JewelryEmbeddingExtractor
# 👆 replace with your filename

# =========================
# Paths
# =========================
MODEL_PATH = "best_model.pth"
DATASET_DIR = Path(r"C:\Users\Admin\Desktop\vitl14\Picture")  # root dataset folder

# =========================
# Helpers
# =========================
def resolve_image_path(name: str) -> str:
    category = name.split("_")[0]
    category_dir = DATASET_DIR / category
    if not category_dir.exists():
        return None
    files = [f for f in category_dir.iterdir() if f.is_file()]
    if not files:
        return None
    for f in files:
        if f.stem == name:
            return str(f)
    file_stems = [f.stem for f in files]
    best_match = difflib.get_close_matches(name, file_stems, n=1, cutoff=0.6)
    if best_match:
        match_stem = best_match[0]
        for f in files:
            if f.stem == match_stem:
                return str(f)
    return None

@st.cache_resource
def load_extractor(model_path=MODEL_PATH, device="auto"):
    return JewelryEmbeddingExtractor(model_path=model_path, device=device)

@st.cache_resource
def get_chromadb_collection():
    """Connect to ChromaDB and get the jewelry collection"""
    try:
        client = chromadb.PersistentClient(path="./chromadb_storage")
        collection = client.get_collection(name="jewelry_collection")
        st.success(f"✅ Connected to ChromaDB - {collection.count()} jewelry items loaded")
        return collection
    except Exception as e:
        st.error(f"❌ ChromaDB connection failed: {e}")
        st.error("Make sure to run your test_chromadb.py script first!")
        return None

# =========================
# Streamlit App
# =========================
st.set_page_config(page_title="Jewelry Matcher", page_icon="💎", layout="wide")
st.title("💎 Jewelry Matcher")
st.write("Upload an unseen jewelry image and find the most similar stored images.")

# Load model + ChromaDB collection
extractor = load_extractor(MODEL_PATH, device="auto")
collection = get_chromadb_collection()

# Only proceed if ChromaDB is connected
if collection is not None:
    
    # =========================
    # Upload Image
    # =========================
    uploaded_file = st.file_uploader("Upload a jewelry image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        query_img = Image.open(uploaded_file).convert("RGB")
        st.subheader("🖼️ Query Image")
        st.image(query_img, caption="Uploaded Image", width=300)
        
        # Extract query embedding
        query_emb = extractor.extract_single_cls_embedding(uploaded_file)
        
        # Get top-K slider
        top_k = st.slider("Select top-K matches to display", 1, 10, 5)
        
        # Search in ChromaDB
        with st.spinner("Searching for similar jewelry..."):
            try:
                results = collection.query(
                    query_embeddings=[query_emb.tolist()],  # ChromaDB expects list format
                    n_results=top_k
                )
                
                st.subheader("🔍 Top Matches")
                
                # Show results side-by-side
                cols = st.columns(top_k)
                
                for col, (jewelry_id, distance, metadata) in zip(
                    cols, 
                    zip(results['ids'][0], results['distances'][0], results['metadatas'][0])
                ):
                    # Convert distance to similarity (ChromaDB returns cosine distance)
                    similarity = 1 - distance
                    jewelry_type = metadata.get('jewelry_type', 'Unknown')
                    
                    # Resolve image path
                    img_path = resolve_image_path(jewelry_id)
                    
                    with col:
                        if img_path:
                            col.image(
                                Image.open(img_path).convert("RGB"), 
                                caption=f"{jewelry_id}\n{jewelry_type}\n({similarity:.3f})", 
                                width=200
                            )
                        else:
                            col.warning(f"{jewelry_id}\n{jewelry_type}\n⚠️ Image not found")
                            
            except Exception as e:
                st.error(f"Search failed: {e}")
    
    # =========================
    # Additional Info
    # =========================
    with st.expander("📊 Collection Statistics"):
        try:
            # Get collection stats
            total_count = collection.count()
            st.write(f"**Total jewelry items:** {total_count}")
            
            # Sample a few items to show jewelry types
            sample_results = collection.query(
                query_embeddings=[np.random.rand(1024).tolist()],
                n_results=min(5, total_count)
            )
            
            jewelry_types = [meta.get('jewelry_type', 'Unknown') for meta in sample_results['metadatas'][0]]
            unique_types = list(set(jewelry_types))
            st.write(f"**Jewelry types available:** {', '.join(unique_types)}")
            
        except Exception as e:
            st.write(f"Could not load statistics: {e}")

else:
    st.warning("⚠️ ChromaDB not connected. Please run `test_chromadb.py` first to set up your jewelry collection.")
    st.code("""
# Run this in your terminal first:
python test_chromadb.py
    """, language="bash")