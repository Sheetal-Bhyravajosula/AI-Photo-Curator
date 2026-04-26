import torchvision.models as models
import torch.nn.functional as F
from extractor import extract_features
import os
import shutil

path = r"C:\Users\sheet\Desktop\Masters\AI Photo Curator Project\Part 1\data\test_batch"
similarity_threshold = 0.95  # Set a threshold for similarity
image_database = {}  # Dictionary to store image paths and their corresponding feature embeddings

for filename in os.listdir(path):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image_path = os.path.join(path, filename)
        features = extract_features(image_path)  # Extract features for the current image
        image_database[image_path] = features  # Store the features in the database

images_list = list(image_database.keys())  # Get a list of image paths from the database
moved_images = set()  # Set to keep track of images that have been moved to avoid duplicates

# Compare the features of each image with every other image in the database
for i in range(len(image_database)):
    image_path = images_list[i]
    features = image_database[image_path]
    for j in range(i + 1, len(image_database)):  # Start from i+1 to avoid redundant comparisons
        other_image_path = images_list[j]
        other_features = image_database[other_image_path]
        if other_image_path in moved_images:  # Check if the other image has already been moved
            continue
        if image_path != other_image_path:  # Avoid comparing the same image
            similarity = F.cosine_similarity(features, other_features)  # Compute cosine similarity
            if similarity > similarity_threshold:  # Check if the similarity exceeds the threshold
                shutil.move(other_image_path, r"C:\Users\sheet\Desktop\Masters\AI Photo Curator Project\Part 1\data\Duplicates")  # Move the similar image to the target directory
                moved_images.add(other_image_path)