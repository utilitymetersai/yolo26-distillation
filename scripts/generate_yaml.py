import yaml
from pathlib import Path

def generate_yolo_yaml(classes_file_path, dataset_dir):
    """
    Reads a classes.txt file and generates a YOLO-compatible data.yaml file.
    """
    classes_file = Path(classes_file_path)
    dataset_dir = Path(dataset_dir)
    yaml_path = dataset_dir / 'data.yaml'
    
    if not classes_file.exists():
        raise FileNotFoundError(f"Classes file not found at: {classes_file}")
        
    # 1. Read classes from file
    with open(classes_file, 'r', encoding='utf-8') as f:
        # Strip whitespace and ignore empty lines
        classes = [line.strip() for line in f.readlines() if line.strip()]
        
    print(f"Loaded {len(classes)} classes from {classes_file.name}")
    
    # 2. Build YAML structure
    yaml_content = {
        'path': str(dataset_dir.absolute()), 
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(classes),
        'names': {i: name for i, name in enumerate(classes)}
    }
    
    # 3. Save to data.yaml
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, sort_keys=False, allow_unicode=True)
        
    print(f"Successfully generated config: {yaml_path}")

if __name__ == "__main__":
    # Local paths for testing
    CLASSES_FILE = r"G:\DS_mixed_scor_ser_labeled_v1_2026\classes.txt"
    PROJECT_DATASET_DIR = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\data"
    
    generate_yolo_yaml(CLASSES_FILE, PROJECT_DATASET_DIR)