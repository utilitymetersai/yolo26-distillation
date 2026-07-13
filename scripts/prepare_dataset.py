import os
import shutil
import random
from pathlib import Path

def create_yolo_dataset(img_dir, label_dir, output_dir, split_ratio=(0.8, 0.1, 0.1)):
    """
    Prepares a YOLO-format dataset by splitting raw images and labels into train/val/test sets.
    """
    img_dir = Path(img_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    
    # 1. Get all images and match them with labels
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [f for f in os.listdir(img_dir) if Path(f).suffix.lower() in valid_extensions]
    
    paired_data = []
    for img_name in images:
        img_path = img_dir / img_name
        label_name = img_path.stem + '.txt'
        label_path = label_dir / label_name
        
        if label_path.exists():
            paired_data.append((img_path, label_path))
            
    if not paired_data:
        raise ValueError("No matching image-label pairs found. Check your directories.")
        
    print(f"Found {len(paired_data)} valid image-label pairs. Shuffling and splitting...")
    
    # 2. Shuffle data
    random.seed(42) 
    random.shuffle(paired_data)
    
    # 3. Calculate split indices
    total = len(paired_data)
    train_end = int(total * split_ratio[0])
    val_end = train_end + int(total * split_ratio[1])
    
    splits = {
        'train': paired_data[:train_end],
        'val': paired_data[train_end:val_end],
        'test': paired_data[val_end:]
    }
    
    # 4. Create directories and copy files
    for split_name, files in splits.items():
        print(f"Processing {split_name} set ({len(files)} items)...")
        
        split_img_dir = output_dir / split_name / 'images'
        split_lbl_dir = output_dir / split_name / 'labels'
        
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, lbl_path in files:
            shutil.copy(img_path, split_img_dir / img_path.name)
            shutil.copy(lbl_path, split_lbl_dir / lbl_path.name)
            
    print(f"Dataset preparation complete! Files saved to {output_dir}")

if __name__ == "__main__":
    RAW_IMAGES = r"G:\DS_mixed_scor_ser_labeled_v1_2026\Images"
    RAW_LABELS = r"G:\DS_mixed_scor_ser_labeled_v1_2026\Labels_yolo"
    PROJECT_DATASET_DIR = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\data"
    
    create_yolo_dataset(RAW_IMAGES, RAW_LABELS, PROJECT_DATASET_DIR)