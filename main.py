import wandb
import os
from roboflow import Roboflow
from ultralytics import YOLO
import logging
import torch
from PIL import Image
from pathlib import Path
from ultralytics.utils import RANK, __version__
from ultralytics import settings
settings.update({"wandb": True})

# Retrieve the API key from Colab secrets
wandb_api_key = os.getenv("ROBOFLOW_API_KEY")

# Log in to wandb using the API key
wandb.login(key=wandb_api_key)

# Initialize wandb
run = wandb.init(project="yolo11l", job_type="train")

# Replace with your Roboflow API key, workspace, project, and version
DATASET_FOLDER = f"/app/People-Detection---Thermal-1"

# --- 2. Conditional Download Logic ---
if not Path(DATASET_FOLDER).exists():
    print(f"Dataset folder '{DATASET_FOLDER}' not found. Downloading...")
    
    # Initialize Roboflow and download
    rf = Roboflow(api_key=os.getenv("WANDB_API_KEY"))
    project = rf.workspace("quanho").project("people-detection-thermal-xgnf1")
    dataset = project.version("1").download("yolov11")
    
    print("Download complete.")
else:
    print(f"Dataset folder '{DATASET_FOLDER}' already exists. Skipping download.")

model = YOLO("/app/trained_models/yolo11l.pt")

def describeModel():
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the saved model
    model.eval()

    # Display model information
    print(f"Model architecture: {model.__class__.__name__}")
    print(f"Model device: {next(model.model.parameters()).device}") # Access parameters via model.model
    print(f"Model type: {type(model)}")
describeModel()

def train_model():
  # Export parameters
    input_shape = (1, 3, 640, 640)  # YOLO models typically use 640x640
    model.train(project="/app/train", name="yolo11l", data="/app/People-Detection---Thermal-1" + '/data.yaml', epochs=100, batch=0.8, plots=True, imgsz=640, hsv_v=0.15, patience=50)
    model.val()
    # Export the model to TensorRT FP16 format
    # model.export(format="engine", half=True)  # creates 'yolo11n.engine'
train_model()
# def inference():
  # Run inference
#     results = model("/content/drive/MyDrive/ML/dataset/People-Detection---Thermal-1/valid/images/0-751_1664273606-5868692_jpg.rf.1a73ab7a930099ba1a6407065d567169.jpg")
#   # Visualize the results
#     for i, r in enumerate(results):
#         # Plot results image
#         im_bgr = r.plot()  # BGR-order numpy array
#         im_rgb = Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image

#         # Show results to screen (in supported environments)
#         r.show()

# inference()

# def score():
#     # Load the exported TensorRT model
#     input_dir = "/content/drive/MyDrive/ML/models"
#     tensorrt_model = YOLO(f"{input_dir}/yolov8n.engine")

#     # Run inference on the test dataset
#     metrics = tensorrt_model.val(data="/content/drive/MyDrive/ML/dataset/People-Detection---Thermal-1/data.yaml", imgsz=640, batch=0.7, conf=0.25, iou=0.5 ,plots=True)

#     # Print the validation metrics
#     print(metrics.box.map)

# score()

