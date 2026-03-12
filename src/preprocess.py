import cv2
import numpy as np
import os

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Loads an image, resizes it, and normalizes pixel values.
    """
    if not os.path.exists(image_path):
        return None
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convert BGR (OpenCV) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    return img

def augment_image(image):
    """
    Placeholder for optional augmentations (e.g., horizontal flip).
    """
    # Example: Horizontal flip
    flipped = cv2.flip(image, 1)
    return flipped

if __name__ == "__main__":
    # Test with a dummy image or path
    test_path = "dataset/images/ISIC_0024306.jpg"
    processed = preprocess_image(test_path)
    if processed is not None:
        print(f"Processed image shape: {processed.shape}")
        print(f"Max pixel value: {processed.max()}")
    else:
        print("Image for testing not found.")
