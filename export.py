from ultralytics import YOLO

model = YOLO("train/yolo11l2/weights/best.pt")  # Load a model

model.export(format="engine", half=True, dynamic=True, nms=True, batch=16)