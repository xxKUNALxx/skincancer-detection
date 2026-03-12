import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from pathlib import Path
import sys

# Add src to path
sys.path.append(os.path.abspath('src'))
from load_data import load_metadata

def generate_charts():
    BASE_DIR = Path(".")
    METADATA_PATH = BASE_DIR / "dataset" / "HAM10000_metadata.csv"
    PARENT_DIR = BASE_DIR.parent
    
    SEARCH_DIRS = [
        BASE_DIR / "dataset" / "images",
        PARENT_DIR / "HAM10000_images_part_1",
        PARENT_DIR / "HAM10000_images_part_2",
    ]
    
    OUTPUT_FOLDER = BASE_DIR / "outputs"
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("Loading data for visualization...")
    df = load_metadata(METADATA_PATH, SEARCH_DIRS)

    if len(df) == 0:
        print("Error: No images found. Cannot generate charts.")
        return

    # 1. Class Distribution Plot
    print("Generating class distribution plot...")
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    ax = sns.countplot(data=df, x='dx', order=df['dx'].value_counts().index, palette='viridis')
    plt.title('Distribution of Skin Lesion Classes in Available Dataset', fontsize=16)
    plt.xlabel('Diagnosis Class', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    
    # Add counts on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha = 'center', va = 'center', xytext = (0, 9), textcoords = 'offset points')
    
    plt.savefig(OUTPUT_FOLDER / "class_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Image Sample Grid
    print("Generating image sample grid...")
    samples = df.sample(min(8, len(df)))
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for i, (idx, row) in enumerate(samples.iterrows()):
        img = cv2.imread(row['image_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img)
        axes[i].set_title(f"Class: {row['dx']}", fontsize=14)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "image_samples.png", dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visuals saved successfully in {OUTPUT_FOLDER}")

if __name__ == "__main__":
    generate_charts()
