import os
import shutil
from sklearn.model_selection import train_test_split

# ✨ CHANGE THIS to your extracted dataset path
data_dir = r"C:\Users\dudde\OneDrive\Documents\Research\Data"


# Folders to create for output
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'test')

# Create train and test directories
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# For each class folder (e.g., Cat, Dog)
for class_name in os.listdir(data_dir):
    class_path = os.path.join(data_dir, class_name)
    
    # Skip if not a folder
    if not os.path.isdir(class_path) or class_name in ['train', 'test']:
        continue
    
    # List images
    images = os.listdir(class_path)
    
    # Split images: 80% train, 20% test
    train_imgs, test_imgs = train_test_split(images, test_size=0.2, random_state=42)

    # Create class folder inside train and test
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

    # Copy train images
    for img in train_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_dir, class_name, img)
        shutil.copy2(src, dst)

    # Copy test images
    for img in test_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(test_dir, class_name, img)
        shutil.copy2(src, dst)

print("✅ Done: Images split into 'train' and 'test' folders successfully.")
