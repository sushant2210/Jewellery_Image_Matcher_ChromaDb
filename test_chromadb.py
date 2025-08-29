import numpy as np
import chromadb
import os

def setup_jewelry_chromadb():
    """
    Load jewelry embeddings and IDs into ChromaDB for testing
    """
    
    # File paths - update these to match your actual paths
    embeddings_path = r'C:\Users\Admin\Desktop\vitl14\jewelry_embeddings_npy\all_embeddings.npy'
    ids_path = r'C:\Users\Admin\Desktop\vitl14\jewelry_embeddings_npy\all_embeddings.txt'
    
    try:
        # Load embeddings and IDs
        print("Loading embeddings...")
        embeddings = np.load(embeddings_path)
        print(f"Loaded embeddings shape: {embeddings.shape}")
        
        print("Loading jewelry IDs...")
        with open(ids_path, 'r') as f:
            jewelry_ids = [line.strip() for line in f.readlines()]
        print(f"Loaded {len(jewelry_ids)} jewelry IDs")
        
        # Verify dimensions match
        if len(jewelry_ids) != embeddings.shape[0]:
            print(f"ERROR: Mismatch - {len(jewelry_ids)} IDs but {embeddings.shape[0]} embeddings")
            return None
            
        # Initialize ChromaDB client with persistent storage
        print("Initializing ChromaDB...")
        client = chromadb.PersistentClient(path="./chromadb_storage")
        
        # Delete existing collection if it exists (for testing)
        try:
            client.delete_collection(name="jewelry_collection")
            print("Deleted existing collection")
        except:
            pass
        
        # Create new collection
        collection = client.create_collection(
            name="jewelry_collection",
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity like your current setup
        )
        print("Created jewelry collection")
        
        # Prepare data for insertion
        print("Preparing data for ChromaDB...")
        
        # Create metadata for each jewelry item
        metadatas = []
        for jewelry_id in jewelry_ids:
            # Extract jewelry type from ID pattern
            if "ER" in jewelry_id:
                jewelry_type = "Earring"
            elif "RG" in jewelry_id:
                jewelry_type = "Ring"
            elif "NK" in jewelry_id:
                jewelry_type = "Necklace"
            else:
                jewelry_type = "Other"
            
            metadatas.append({
                "jewelry_type": jewelry_type,
                "full_id": jewelry_id
            })
        
        # Insert all data into ChromaDB
        print("Inserting data into ChromaDB...")
        collection.add(
            embeddings=embeddings.tolist(),  # ChromaDB expects list format
            metadatas=metadatas,
            ids=jewelry_ids  # Use jewelry names as unique IDs
        )
        
        print(f"Successfully inserted {len(jewelry_ids)} jewelry items into ChromaDB!")
        
        # Test the collection
        print("\n--- Testing Collection ---")
        print(f"Collection count: {collection.count()}")
        
        return collection
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    collection = setup_jewelry_chromadb()
    
    if collection:
        print("\n🎉 ChromaDB setup successful!")
        print("You can now integrate this with your Streamlit app.")
    else:
        print("❌ Setup failed. Check the error messages above.")