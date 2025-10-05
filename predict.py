from ultralytics import YOLO
from PIL import Image
import cv2

# model = YOLO("/app/trained_models/yolov8n.pt")
model = YOLO("/app/train/yolo11l2/weights/best.engine")

def inference():
#   Run inference
    results = model.predict("/app/People-Detection---Thermal-1/test/images/FLIR_02066_jpeg_jpg.rf.b6c07f8ee8b21702d3da6d0ba287d880.jpg", conf=0.45, half=True, visualize=True)
  # Visualize the results
    for i, r in enumerate(results):
        # Plot results image
        im_bgr = r.plot()  # BGR-order numpy array
        im_rgb = Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image
        im_rgb.save("/app/image1.jpeg", format='JPEG', quality=90) 
        # Show results to screen (in supported environments)
        # r.show()

inference()