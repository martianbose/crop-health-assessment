# Crop Health Assessment Using Pattern Recognition and Machine Learning

Six-class PlantVillage tomato foliar pathology classifier comparing 12-D handcrafted features (6 GLCM + 6 RGB stats) against a 3-block CustomCropCNN.

## Canonical Benchmark (N = 330, 70/15/15 Split)
- SVM (RBF, C=1, gamma=0.01): 94.00% (47/50)
- Random Forest (250 trees, max_depth=10): 92.00% (46/50)
- CustomCropCNN (3-block, 15 epochs): 90.00% (45/50)

> Note: experiments/defense_slides_n6225.pptx records a separate N=6,225 run (92.6% CNN).
