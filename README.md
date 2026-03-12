# Skin Cancer Detection Preprocessing

This project provides a modular pipeline for preprocessing the **HAM10000 dataset** for skin cancer detection. It focuses on data loading, exploration, image preprocessing, and stratified splitting.

## Project Structure

```
skin-cancer-preprocessing
│
├── dataset/                # Place HAM10000_metadata.csv and images/ here
├── src/
│   ├── load_data.py        # Metadata loading and path mapping
│   ├── preprocess.py      # Image resizing and normalization
│   └── split_data.py      # Stratified train/val/test splitting
├── notebooks/
│   └── data_exploration.ipynb  # EDA and visualization
├── processed_data/         # Output directory for split metadata
├── requirements.txt        # Project dependencies
└── README.md
```

## Setup

1. **Clone the repository.**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download the HAM10000 dataset:**
   - Place `HAM10000_metadata.csv` in the `dataset/` folder.
   - You can place your images in `dataset/images/` **OR** leave them in folders like `HAM10000_images_part_1` in the parent directory.
   - The pipeline intelligently searches for images in both the project `dataset` folder and the parent directory to accommodate split dataset downloads (e.g., Part 1 vs Part 2).

## Pipeline Usage

### 1. Data Exploration
Open `notebooks/data_exploration.ipynb` to visualize the class distribution. The notebook is updated to filter out missing images automatically.

### 2. Preprocessing & Splitting
Run the splitting script:
```bash
python src/split_data.py
```
**Note:** Since you only have Part 1 (~5k images), the script will automatically detect which images are present and perform the 70/15/15 split only on the available files.

### 3. Image Preprocessing
The `src/preprocess.py` module contains functions to:
- Resize images to $224 \times 224$ (standard for EfficientNet/CNNs).
- Normalize pixel values to the range $[0, 1]$.
- Convert images to NumPy arrays.

## Data Details
The dataset contains 7 classes:
- **nv**: Melanocytic nevi
- **mel**: Melanoma
- **bkl**: Benign keratosis-like lesions
- **bcc**: Basal cell carcinoma
- **akiec**: Actinic keratoses and intraepithelial carcinoma
- **vasc**: Vascular lesions
- **df**: Dermatofibroma

## Future Work
- Implement Deep Learning models (EfficientNet, ResNet).
- Add real-time data augmentation.
- Deploy as a web application for image-based screening.
