# YOLO26 Knowledge Distillation for Edge Devices 🚀

![Python](https://img.shields.io/badge/python-3.10-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-grey?style=for-the-badge&logo=onnx&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/LiteRT%20(TFLite)-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics_YOLO26-black?style=for-the-badge&logo=yolo&logoColor=white)

A complete, open-source pipeline for distilling a large YOLO26 object detection model into a highly efficient nano model, optimized for edge deployment (Nvidia Jetson, Raspberry Pi, Mobile).

> 🛒 **Premium Datasets & Pre-trained Models:** High-quality datasets and production-ready YOLO26 weights for utility meter recognition are available at [utilitymeters.ai](https://utilitymeters.ai).

---

## 🎓 1. The Teacher Model (Baseline)
Knowledge Distillation (KD) requires a highly accurate "Teacher" model. For this pipeline, we initially trained a large **YOLO26l** model to serve as our baseline and guide the smaller model. 

**Teacher Model Metrics:**
* **mAP@0.5:** 96.0%
* **mAP@0.5:0.95:** 75.0%
* **Input Resolution:** 640x640

## ⚡ 2. The Student Model (Nano for Edge)
To achieve real-time inference on edge hardware without sacrificing significant accuracy, we selected the smallest and lightest architecture: **YOLO26n**. Through Channel-Wise Distillation (CWD), this nano model learns to mimic the spatial feature maps of the large teacher model, capturing its "knowledge" in a fraction of the size.

## 🗂️ 3. Dataset Preparation
You can use the exact same dataset used to train your teacher model or collect a new one. We provide utility scripts to automatically format raw images and YOLO labels into a clean train/val/test split.

```bash
# 1. Organize raw images and labels into standard YOLO structure (80/10/10 split)
python scripts/prepare_dataset.py

# 2. Automatically generate the data.yaml configuration file based on your classes
python scripts/generate_yaml.py
```

## 🧠 4. Distillation Training
Once the dataset configuration is ready, you can initiate the knowledge distillation process. The `distill.py` script automatically handles the complex loss calculations (combining KL Divergence with standard YOLO loss).

```bash
# Start the distillation pipeline
python scripts/distill.py

```

## 📈 5. Training Results & Metrics
Below are the training graphs generated during our distillation process, demonstrating stable convergence and minimal loss.

![Training Results](assets/results.png)

### 📊 Teacher vs. Student Comparison
The distillation process yielded exceptional results. We maintained incredibly high accuracy while drastically reducing the model's footprint:

* **Student mAP@0.5:** 94.2% *(Only a 1.8% drop from the massive Teacher model)*
* **Student mAP@0.5:0.95:** 69.9% *(Only a 5.1% drop)*
* **Final Model Size:** **5,303 KB** (~5.1 MB)

This minimal drop in accuracy, paired with the microscopic weight size, makes the distilled YOLO26n the absolute perfect choice for heavily constrained edge environments.

## ⚙️ 6. Export for Production (Edge Deployment)
A trained `.pt` model is often too heavy for specialized edge inference engines. We provide a streamlined export script (`scripts/export.py`) to convert the distilled model into highly optimized formats:

* **ONNX:** Standardized format, optimized with graph simplification. Works flawlessly on all operating systems.
* **LiteRT (INT8):** Formerly TensorFlow Lite. We apply post-training static quantization (PTQ) to compress the weights to 8-bit integers. 

> ⚠️ **Note on INT8 Export:** Native LiteRT compilation requires **Linux** or **macOS**. If you are on Windows, you will need to set up WSL (Windows Subsystem for Linux) or use a cloud environment (like Google Colab) to perform the INT8 quantization.

```bash
# Run the export pipeline
python scripts/export.py
```

## 🚀 Skip the Setup: Ready-to-Use Edge Solutions
Building datasets, training teacher models, tuning distillation parameters, and configuring Linux quantization pipelines requires significant engineering time. 

If you want to bypass the environment setup and deploy immediately, visit **[utilitymeters.ai](https://utilitymeters.ai)** to purchase:

* Fully curated and expertly labeled global utility meter datasets.
* Production-ready, heavily optimized YOLO26 models pre-compiled for your specific hardware (ONNX, TFLite INT8, CoreML).
* Custom AI development and consulting services.

*Developed by the [UtilityMeters AI](https://utilitymeters.ai) Team.*