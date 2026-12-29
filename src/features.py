from pathlib import Path
import cv2, numpy as np
from skimage.feature import graycomatrix, graycoprops

CLASSES = ["Healthy", "Bacterial_Spot", "Early_Blight", "Late_Blight", "Septoria_Leaf_Spot", "Leaf_Mold"]

def extract_handcrafted_features(image_path: str | Path) -> np.ndarray:
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None: raise ValueError(f"Unable to read: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    color = np.concatenate([np.mean(img_resized, axis=(0, 1)), np.std(img_resized, axis=(0, 1))]).astype(np.float32)
    gray_64 = (cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY) // 4).astype(np.uint8)
    glcm = graycomatrix(gray_64, distances=[1], angles=[0.0, np.pi/4, np.pi/2, 3*np.pi/4], levels=64, symmetric=True, normed=True)
    tex = np.array([np.mean(graycoprops(glcm, p)) for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")], dtype=np.float32)
    return np.concatenate([tex, color])
