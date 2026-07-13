import os
import platform
from pathlib import Path
from ultralytics import YOLO

def export_model(model_path, data_yaml_path, target_size=(640, 640)):
    """
    Exports a trained YOLO model to ONNX and LiteRT (INT8) formats.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {model_path}")
        
    print(f"Loading model from {model_path}...")
    model = YOLO(str(model_path))

    # 1. Export to ONNX (Works everywhere)
    print("\n--- Exporting to ONNX ---")
    model.export(
        format="onnx",
        imgsz=target_size,
        simplify=True,
        opset=12
    )

    # 2. Export to LiteRT / TFLite (INT8 Quantization)
    print("\n--- Exporting to LiteRT (INT8) ---")
    current_os = platform.system()
    if current_os == "Windows":
        print("⚠️ Warning: LiteRT (INT8) export is natively supported only on Linux and macOS by Ultralytics.")
        print("To export to INT8 on Windows, please use WSL (Windows Subsystem for Linux) or a cloud instance.")
        print("Skipping LiteRT export...")
    else:
        # Correct updated syntax for the latest Ultralytics version
        model.export(
            format="litert",         
            imgsz=target_size,
            quantize='int8',         # Updated parameter 
            data=str(data_yaml_path) 
        )
    
    print("\nExport pipeline finished!")

if __name__ == "__main__":
    TRAINED_MODEL_PATH = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\runs\train_distilled_yolo26-2\weights\best.pt"
    DATA_YAML = r"C:\Users\Igor_\OneDrive\Desktop\GitMeters\data\data.yaml"
    
    export_model(TRAINED_MODEL_PATH, DATA_YAML)