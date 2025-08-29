import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from pathlib import Path
import pickle
import logging
from tqdm import tqdm
from typing import List, Dict, Optional, Tuple
import glob

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class JewelryEmbeddingExtractor:
    def __init__(self, model_path: str, device: str = 'auto'):
        """
        Initialize the jewelry embedding extractor
        
        Args:
            model_path: Path to your best_model.pth file
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.device = self._setup_device(device)
        self.model = self._load_model(model_path)
        self.transforms = self._setup_transforms()
        
    def _setup_device(self, device: str) -> torch.device:
        """Setup computation device"""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        return torch.device(device)
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load the trained DINOv2 model with robust checkpoint handling"""
        try:
            logger.info(f"Loading checkpoint from {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # Extract model state dict
            model_state_dict = checkpoint['model_state_dict']
            logger.info(f"Found {len(model_state_dict)} parameters in checkpoint")
            
            # Load pretrained DINOv2 architecture
            logger.info("Loading DINOv2 ViT-L/14 architecture")
            model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', pretrained=False)
            
            # Extract backbone weights (remove 'backbone.' prefix)
            dinov2_state_dict = {}
            projection_weights = {}
            
            for key, value in model_state_dict.items():
                if key.startswith('backbone.'):
                    # Remove 'backbone.' prefix to match DINOv2 model
                    new_key = key[9:]  # Remove 'backbone.'
                    dinov2_state_dict[new_key] = value
                elif key.startswith('projection'):
                    # Store projection weights separately
                    projection_weights[key] = value
            
            logger.info(f"Extracted {len(dinov2_state_dict)} backbone weights")
            logger.info(f"Found {len(projection_weights)} projection weights")
            
            # Load the backbone weights into DINOv2 model
            missing_keys, unexpected_keys = model.load_state_dict(dinov2_state_dict, strict=False)
            
            if missing_keys:
                logger.warning(f"Missing keys: {len(missing_keys)} (this is usually fine)")
            if unexpected_keys:
                logger.warning(f"Unexpected keys: {len(unexpected_keys)}")
            
            logger.info("Successfully loaded custom trained weights!")
            
            model = model.to(self.device)
            model.eval()
            
            # Store projection weights for potential future use
            if hasattr(model, 'projection_weights'):
                model.projection_weights = projection_weights
            
            logger.info(f"Model loaded successfully on {self.device}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading custom model: {e}")
            logger.info("Falling back to pretrained DINOv2")
            
            try:
                # Fallback to pretrained model
                model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', pretrained=True)
                model = model.to(self.device)
                model.eval()
                logger.info("Successfully loaded pretrained DINOv2 as fallback")
                return model
            except Exception as fallback_error:
                logger.error(f"Fallback failed: {fallback_error}")
                raise
    
    def _setup_transforms(self) -> transforms.Compose:
        """Setup image preprocessing transforms for DINOv2"""
        return transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # DINOv2/ImageNet normalization
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def extract_embedding(self, image_path: str) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive embeddings from a jewelry image
        
        Args:
            image_path: Path to jewelry image
            
        Returns:
            Dictionary containing different types of embeddings
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transforms(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Get model outputs
                outputs = self.model.forward_features(image_tensor)
                
                # Extract different embedding types
                embeddings = {}
                
                # 1. CLS token (global representation) - Most commonly used
                cls_token = outputs['x_norm_clstoken'].cpu().numpy().squeeze()
                embeddings['cls_token'] = cls_token
                
                # 2. Patch tokens (spatial features)
                patch_tokens = outputs['x_norm_patchtokens'].cpu().numpy().squeeze()
                embeddings['patch_tokens'] = patch_tokens
                
                # 3. Average of patch tokens (alternative global representation)
                patch_avg = patch_tokens.mean(axis=0)
                embeddings['patch_average'] = patch_avg
                
                # 4. Jewelry-focused regions (avoiding background)
                patch_grid = patch_tokens.reshape(16, 16, -1)  # 16x16 spatial grid
                
                # Center region (main jewelry piece)
                center_region = patch_grid[6:10, 6:10].mean(axis=(0, 1))
                embeddings['center_region'] = center_region
                
                # Inner region (jewelry + close details)
                inner_region = patch_grid[4:12, 4:12].mean(axis=(0, 1))
                embeddings['inner_region'] = inner_region
                
                # Core jewelry region (most focused)
                core_region = patch_grid[5:11, 5:11].mean(axis=(0, 1))
                embeddings['core_region'] = core_region
                
            return embeddings
            
        except Exception as e:
            logger.error(f"Error extracting embedding from {image_path}: {e}")
            return None
    
    def extract_single_cls_embedding(self, image_path: str) -> np.ndarray:
        """
        Extract only CLS token embedding (most efficient for similarity search)
        
        Args:
            image_path: Path to jewelry image
            
        Returns:
            CLS token embedding as numpy array
        """
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transforms(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.forward_features(image_tensor)
                cls_embedding = outputs['x_norm_clstoken'].cpu().numpy().squeeze()
            
            return cls_embedding
            
        except Exception as e:
            logger.error(f"Error extracting CLS embedding from {image_path}: {e}")
            return None
    
    def batch_extract_embeddings(self, image_paths: List[str], 
                                embedding_type: str = 'cls_only',
                                save_path: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Extract embeddings from multiple images
        
        Args:
            image_paths: List of image paths
            embedding_type: 'cls_only' (fast) or 'comprehensive' (detailed)
            save_path: Path to save embeddings (.pkl or .npz)
            
        Returns:
            Dictionary with embeddings for each image
        """
        all_embeddings = {}
        
        for img_path in tqdm(image_paths, desc="Extracting embeddings"):
            img_name = Path(img_path).stem
            
            try:
                if embedding_type == 'cls_only':
                    embedding = self.extract_single_cls_embedding(img_path)
                    if embedding is not None:
                        all_embeddings[img_name] = embedding
                else:  # comprehensive
                    embeddings = self.extract_embedding(img_path)
                    if embeddings is not None:
                        all_embeddings[img_name] = embeddings
                        
            except Exception as e:
                logger.error(f"Failed to process {img_path}: {e}")
                continue
        
        # Save embeddings if path provided
        if save_path:
            self._save_embeddings(all_embeddings, save_path)
        
        logger.info(f"Successfully processed {len(all_embeddings)} images")
        return all_embeddings
    
    def _save_embeddings(self, embeddings: Dict, save_path: str):
        """Save embeddings to file"""
        save_path = Path(save_path)
        
        if save_path.suffix == '.npy':
            # Convert embeddings dict to structured arrays for .npy
            if isinstance(list(embeddings.values())[0], dict):
                # Comprehensive embeddings - save each type separately
                save_dir = save_path.parent / save_path.stem
                save_dir.mkdir(exist_ok=True)
                
                # Get all embedding types
                emb_types = set()
                for img_embeddings in embeddings.values():
                    emb_types.update(img_embeddings.keys())
                
                # Save each embedding type as separate .npy file
                for emb_type in emb_types:
                    type_embeddings = []
                    img_names = []
                    for img_name, img_embeddings in embeddings.items():
                        if emb_type in img_embeddings:
                            type_embeddings.append(img_embeddings[emb_type])
                            img_names.append(img_name)
                    
                    if type_embeddings:
                        emb_array = np.stack(type_embeddings)
                        np.save(save_dir / f"{emb_type}.npy", emb_array)
                        # Save corresponding image names
                        with open(save_dir / f"{emb_type}_names.txt", 'w') as f:
                            f.write('\n'.join(img_names))
                
                logger.info(f"Comprehensive embeddings saved to {save_dir}")
            else:
                # Simple CLS embeddings
                img_names = list(embeddings.keys())
                emb_array = np.stack(list(embeddings.values()))
                np.save(save_path, emb_array)
                
                # Save image names mapping
                names_path = save_path.with_suffix('.txt')
                with open(names_path, 'w') as f:
                    f.write('\n'.join(img_names))
                
                logger.info(f"Embeddings saved to {save_path}")
                logger.info(f"Image names saved to {names_path}")
                
        elif save_path.suffix == '.npz':
            # For npz format (compressed numpy)
            if isinstance(list(embeddings.values())[0], dict):
                flat_embeddings = {}
                for img_name, img_embeddings in embeddings.items():
                    for emb_type, emb_data in img_embeddings.items():
                        key = f"{img_name}_{emb_type}"
                        flat_embeddings[key] = emb_data
                np.savez_compressed(save_path, **flat_embeddings)
            else:
                np.savez_compressed(save_path, **embeddings)
            logger.info(f"Embeddings saved to {save_path}")
        else:
            # Default to pickle format
            save_path = save_path.with_suffix('.pkl')
            with open(save_path, 'wb') as f:
                pickle.dump(embeddings, f)
            logger.info(f"Embeddings saved to {save_path}")

    def collect_images_from_folder(self, folder_path: str) -> Dict[str, List[str]]:
        """
        Collect all images from subfolders (RG, NK, ER, etc.)
        
        Args:
            folder_path: Path to main folder containing subfolders
            
        Returns:
            Dictionary mapping subfolder names to lists of image paths
        """
        folder_path = Path(folder_path)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.JPG', '.JPEG', '.PNG', '.BMP', '.TIFF', '.WEBP'}
        
        subfolder_images = {}
        
        # Get all subfolders
        for subfolder in folder_path.iterdir():
            if subfolder.is_dir():
                subfolder_name = subfolder.name
                image_paths = set()  # Use set to avoid duplicates
                
                # Collect all images in this subfolder
                for file_path in subfolder.iterdir():
                    if file_path.is_file() and file_path.suffix in image_extensions:
                        image_paths.add(str(file_path))
                
                if image_paths:
                    # Convert set back to sorted list
                    subfolder_images[subfolder_name] = sorted(list(image_paths))
                    logger.info(f"Found {len(image_paths)} images in {subfolder_name}")
                    
                    # Debug: Show first few filenames
                    sample_files = [Path(p).name for p in sorted(list(image_paths))[:3]]
                    logger.info(f"  Sample files: {sample_files}")
        
        total_images = sum(len(paths) for paths in subfolder_images.values())
        logger.info(f"Total images found: {total_images} across {len(subfolder_images)} categories")
        
        return subfolder_images

    def extract_embeddings_by_category(self, folder_path: str, 
                                     embedding_type: str = 'cls_only',
                                     output_dir: str = 'embeddings_output') -> Dict[str, Dict]:
        """
        Extract embeddings for all images organized by category/subfolder
        
        Args:
            folder_path: Path to main folder (e.g., 'C:/Users/Admin/Desktop/vitl14/Picture')
            embedding_type: 'cls_only' or 'comprehensive'
            output_dir: Directory to save embeddings
            
        Returns:
            Dictionary with embeddings organized by category
        """
        # Collect images by subfolder
        subfolder_images = self.collect_images_from_folder(folder_path)
        
        if not subfolder_images:
            logger.error("No images found in any subfolders!")
            return {}
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        all_category_embeddings = {}
        
        # Process each category (subfolder)
        for category, image_paths in subfolder_images.items():
            logger.info(f"Processing category: {category} ({len(image_paths)} images)")
            
            # Extract embeddings for this category
            category_embeddings = self.batch_extract_embeddings(
                image_paths=image_paths,
                embedding_type=embedding_type,
                save_path=None  # We'll save manually
            )
            
            if category_embeddings:
                # Save category embeddings as .npy file
                category_output_path = output_path / f"{category}_embeddings.npy"
                self._save_embeddings(category_embeddings, str(category_output_path))
                
                all_category_embeddings[category] = category_embeddings
        
        # Also save combined embeddings
        if all_category_embeddings:
            # Combine all embeddings
            combined_embeddings = {}
            for category, cat_embeddings in all_category_embeddings.items():
                for img_name, embedding in cat_embeddings.items():
                    # Add category prefix to avoid name conflicts
                    combined_key = f"{category}_{img_name}"
                    combined_embeddings[combined_key] = embedding
            
            combined_path = output_path / "all_embeddings.npy"
            self._save_embeddings(combined_embeddings, str(combined_path))
            
            logger.info(f"Combined embeddings saved with {len(combined_embeddings)} total images")
        
        return all_category_embeddings

def load_embeddings(file_path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Load saved embeddings from .npy file
    
    Returns:
        Tuple of (embeddings_array, image_names)
    """
    file_path = Path(file_path)
    
    if file_path.suffix == '.npy':
        embeddings = np.load(file_path)
        # Load corresponding names file
        names_path = file_path.with_suffix('.txt')
        if names_path.exists():
            with open(names_path, 'r') as f:
                names = f.read().strip().split('\n')
        else:
            names = [f"image_{i}" for i in range(len(embeddings))]
        return embeddings, names
    elif file_path.suffix == '.pkl':
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            names = list(data.keys())
            embeddings = np.stack(list(data.values()))
            return embeddings, names
        return data
    elif file_path.suffix == '.npz':
        return dict(np.load(file_path))
    else:
        raise ValueError("Unsupported file format. Use .npy, .pkl or .npz")

# Example usage for your specific folder structure
if __name__ == "__main__":
    # Initialize the extractor
    extractor = JewelryEmbeddingExtractor(
        model_path='best_model.pth',  # Your model path
        device='auto'  # Will use GPU if available
    )
    
    # Your folder structure
    main_folder = r"C:\Users\Admin\Desktop\vitl14\Picture"
    
    # Method 1: Process all subfolders and save as .npy files
    print("Processing all jewelry categories...")
    category_embeddings = extractor.extract_embeddings_by_category(
        folder_path=main_folder,
        embedding_type='cls_only',  # Fast CLS embeddings
        output_dir='jewelry_embeddings_npy'
    )
    
    # This will create:
    # - jewelry_embeddings_npy/RG_embeddings.npy
    # - jewelry_embeddings_npy/RG_embeddings.txt (image names)
    # - jewelry_embeddings_npy/NK_embeddings.npy  
    # - jewelry_embeddings_npy/NK_embeddings.txt
    # - jewelry_embeddings_npy/ER_embeddings.npy
    # - jewelry_embeddings_npy/ER_embeddings.txt
    # - jewelry_embeddings_npy/all_embeddings.npy (combined)
    # - jewelry_embeddings_npy/all_embeddings.txt
    
    # Method 2: Process specific subfolder only
    subfolder_images = extractor.collect_images_from_folder(main_folder)
    if 'RG' in subfolder_images:
        rg_images = subfolder_images['RG']  # Just RG category
        rg_embeddings = extractor.batch_extract_embeddings(
            image_paths=rg_images,
            embedding_type='cls_only',
            save_path='RG_only_embeddings.npy'
        )
    
    # Method 3: Load saved embeddings
    print("\nLoading saved embeddings...")
    if os.path.exists('jewelry_embeddings_npy/RG_embeddings.npy'):
        embeddings_array, image_names = load_embeddings('jewelry_embeddings_npy/RG_embeddings.npy')
        print(f"Loaded RG embeddings: {embeddings_array.shape}")
        print(f"First few image names: {image_names[:3]}")
    
    # Method 4: Get all images from all subfolders as one list
    all_images = []
    subfolder_images = extractor.collect_images_from_folder(main_folder)
    for category, image_paths in subfolder_images.items():
        all_images.extend(image_paths)
    
    print(f"\nTotal images across all categories: {len(all_images)}")
    
    print("\nEmbedding extraction completed!")
    print("Check the 'jewelry_embeddings_npy' folder for your .npy files.")