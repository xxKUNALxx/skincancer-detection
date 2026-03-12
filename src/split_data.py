import pandas as pd
from sklearn.model_selection import train_test_split
import os
from pathlib import Path

def split_dataset(metadata_df, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42):
    """
    Splits the dataset into train, validation, and test sets using stratified sampling.
    """
    # Ensure sizes sum up to 1.0
    assert abs(train_size + val_size + test_size - 1.0) < 1e-9
    
    # First split: Train vs (Val + Test)
    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        metadata_df, 
        test_size=temp_size, 
        random_state=random_state, 
        stratify=metadata_df['dx']
    )
    
    # Second split: Val vs Test
    relative_val_size = val_size / temp_size
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=1 - relative_val_size, 
        random_state=random_state, 
        stratify=temp_df['dx']
    )
    
    return train_df, val_df, test_df

def save_splits(train_df, val_df, test_df, output_dir):
    """
    Saves the split metadata to the processed_data directory.
    """
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "validation.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print(f"Splits saved to {output_dir}")

if __name__ == "__main__":
    # Example usage
    from load_data import load_metadata
    
    BASE_DIR = Path(__file__).resolve().parent.parent
    PARENT_DIR = BASE_DIR.parent
    METADATA_PATH = BASE_DIR / "dataset" / "HAM10000_metadata.csv"
    OUTPUT_DIR = BASE_DIR / "processed_data"
    
    # Potential directories where user might have stored images
    SEARCH_DIRS = [
        BASE_DIR / "dataset" / "images",
        PARENT_DIR / "HAM10000_images_part_1",
        PARENT_DIR / "HAM10000_images_part_2",
        PARENT_DIR / "images"
    ]
    
    try:
        print("Loading and filtering dataset...")
        data = load_metadata(METADATA_PATH, SEARCH_DIRS)
        
        if len(data) == 0:
            print("Error: No images found in search directories.")
        else:
            train, val, test = split_dataset(data)
            save_splits(train, val, test, OUTPUT_DIR)
            
            print(f"\nFinal Split Statistics:")
            print(f"Train size: {len(train)}")
            print(f"Val size: {len(val)}")
            print(f"Test size: {len(test)}")
            
    except Exception as e:
        print(f"Error during splitting: {e}")
