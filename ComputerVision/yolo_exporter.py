# export_yolo.py — run this ONCE
from ultralytics import YOLO

# Downloads YOLOv8n automatically (n = nano, smallest/fastest)
model = YOLO("yolov8m.pt")

# Export to ONNX format — this is what ML.NET reads
model.export(format="onnx", imgsz=640, opset=12)

# Produces: yolov8n.onnx  ← copy this to your ASP.NET project