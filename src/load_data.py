import pandas as pd
import os
from pathlib import Path

def load_metadata(csv_path, search_dirs):
    """
    Loads HAM10000 metadata and maps image IDs to their absolute paths.
    Filters out any records where the image cannot be found in search_dirs.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata file not found at {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    def find_image(image_id):
        for d in search_dirs:
            if not os.path.exists(d):
                continue
            # Try immediate folder first
            for ext in ['.jpg', '.jpeg', '.png']:
                path = os.path.join(d, f"{image_id}{ext}")
                if os.path.exists(path):
                    return path
            
            # search one level deeper for nested folders (common in Kaggle downloads)
            for root, dirs, files in os.walk(d):
                for ext in ['.jpg', '.jpeg', '.png']:
                    if f"{image_id}{ext}" in files:
                        return os.path.join(root, f"{image_id}{ext}")
        return None

    print("Mapping images and filtering missing files...")
    df['image_path'] = df['image_id'].apply(find_image)
    
    initial_count = len(df)
    df = df.dropna(subset=['image_path']).reset_index(drop=True)
    final_count = len(df)
    
    if final_count < initial_count:
        print(f"Warning: Missing {initial_count - final_count} images. Proceeding with {final_count} found images.")
    
    return df

def get_dataset_info(df):
    """
    Prints basic statistics about the dataset.
    """
    print(f"Total available images: {len(df)}")
    if len(df) > 0:
        print("\nClass distribution:")
        print(df['dx'].value_counts())
        print("\nColumns:", df.columns.tolist())

if __name__ == "__main__":
    # Example usage
    BASE_DIR = Path(__file__).resolve().parent.parent
    PARENT_DIR = BASE_DIR.parent
    METADATA_PATH = BASE_DIR / "dataset" / "HAM10000_metadata.csv"
    
    # Potential directories where user might have stored images
    SEARCH_DIRS = [
        BASE_DIR / "dataset" / "images",
        PARENT_DIR / "HAM10000_images_part_1",
        PARENT_DIR / "HAM10000_images_part_2",
        PARENT_DIR / "images"
    ]
    
    try:
        data = load_metadata(METADATA_PATH, SEARCH_DIRS)
        get_dataset_info(data)
    except Exception as e:
        print(f"Error: {e}")
