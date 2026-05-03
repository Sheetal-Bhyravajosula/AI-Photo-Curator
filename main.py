import os
import shutil
import cv2
import torchvision.models as models
import torch.nn.functional as F
from extractor import extract_features
from blur_detector import is_blurry

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = r"C:\Users\sheet\Desktop\Masters\Projects\AI Photo Curator Project\data"
TEST_BATCH_DIR = os.path.join(BASE_DIR, "test_batch")
BLURRED_DIR = os.path.join(BASE_DIR, "Blurred_Images")
DUPLICATES_DIR = os.path.join(BASE_DIR, "Duplicates")

SIMILARITY_THRESHOLD = 0.95 

# Ensure destination folders exist
os.makedirs(BLURRED_DIR, exist_ok=True)
os.makedirs(DUPLICATES_DIR, exist_ok=True)

# ==========================================
# STEP 1: GATHER & FILTER BLURRY IMAGES
# ==========================================
sharp_images_list = [] # New list to safely hold the good photos

for filename in os.listdir(TEST_BATCH_DIR):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        image_path = os.path.join(TEST_BATCH_DIR, filename)
        
        image = cv2.imread(image_path)
        if is_blurry(image):
            shutil.move(image_path, os.path.join(BLURRED_DIR, filename))
        else:
            sharp_images_list.append(image_path) # Only save it if it's sharp

# ==========================================
# STEP 2: EXTRACT FEATURES
# ==========================================
image_database = {} 

for image_path in sharp_images_list:
    features = extract_features(image_path)
    image_database[image_path] = features

# ==========================================
# STEP 3: FIND & MOVE DUPLICATES
# ==========================================
images_list_filtered = list(image_database.keys())
moved_images = set() 

for i in range(len(images_list_filtered)):
    image_path = images_list_filtered[i]
    
    if image_path in moved_images:
        continue
        
    features = image_database[image_path]
    
    for j in range(i + 1, len(images_list_filtered)):
        other_image_path = images_list_filtered[j]
        
        if other_image_path in moved_images:
            continue
            
        other_features = image_database[other_image_path]
        similarity = F.cosine_similarity(features, other_features) 
        
        if similarity > SIMILARITY_THRESHOLD:
            filename = os.path.basename(other_image_path)
            shutil.move(other_image_path, os.path.join(DUPLICATES_DIR, filename))
            moved_images.add(other_image_path)

print("Curation Complete!")