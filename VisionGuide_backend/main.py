import cv2
import numpy as np
from flask import Flask, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLOv8 Nano model
model = YOLO('yolov8n.pt')  # Or use 'yolov5s.pt' for YOLOv5

# Approximate real-world object widths in meters
REAL_WIDTHS = {
    "person": 0.45,
    "car": 1.8,
    "bicycle": 0.6,
    "dog": 0.5,
    "student desk": 1.2,
    "chair": 0.5,
    "blackboard": 2.5,
    "whiteboard": 1.8,
    "computer": 0.6,
    "laptop": 0.3,
    "book": 0.2,
    "notebook": 0.25,
    "teacher desk": 1.5,
    "projector": 0.3,
    "screen": 2.0,
    "book shelf": 1.5,
    "calculator": 0.15,
    "bag": 0.3,
    "backpack": 0.3,
    "paper": 0.1,
    "pen": 0.02,
    "pencil": 0.02,
    "whiteboard marker": 0.03,
    "chalk": 0.05,
    "flash drive": 0.05,
    "smartphone": 0.07,
    "tablet": 0.15,
    "clock": 0.3,
    "printer": 0.5,
    "scanner": 0.4,
    "bookshelf": 1.8,
    "file cabinet": 0.8,
    "trash can": 0.4,
    "recycling bin": 0.4,
    "papers pile": 0.4,
    "water bottle": 0.1,
    "lunch box": 0.2,
    "soda can": 0.06,
    "shelf": 1.5,
    "stapler": 0.1,
    "mouse": 0.1,
    "keyboard": 0.4,
    "speaker": 0.2,
    "headphones": 0.2,
    "camera": 0.15,
    "projector screen": 1.8,
    "television": 1.0,
    "air conditioner": 0.8,
    "printer paper": 0.25,
    "whiteboard eraser": 0.1,
    "USB cable": 0.05,
    "power strip": 0.3,
    "extension cord": 0.5,
    "router": 0.2,
    "microwave": 0.6,
    "fridge": 0.7,
    "dishwasher": 0.6,
    "water cooler": 0.3,
    "fan": 0.4,
    "lamp": 0.3,
    "door": 0.9,
    "window": 1.2,
    "easel": 0.7,
    "exam paper": 0.2,
    "test tube rack": 0.2,
    "beaker": 0.2,
    "ruler": 0.3,
    "calculator": 0.15,
    "magnifying glass": 0.1,
    "microscope": 0.3,
    "petrol pump": 0.5,
    "art easel": 0.8,
    "drawing board": 1.2,
    "book bag": 0.3,
    "furniture": 2.0,
    "projector stand": 0.5,
    "chalk holder": 0.1,
    "globe": 0.3,
    "binoculars": 0.2,
    "whiteboard stand": 0.5,
    "lamp post": 0.3,
    "computation board": 1.5,
    "data cable": 0.05,
    "electric fan": 0.4,
    "chalkboard eraser": 0.1,
    "projector bulb": 0.05,
    "trash bin": 0.4,
    "recycling container": 0.5,
    "highlighter": 0.03,
    "staple remover": 0.1,
    "business card holder": 0.1,
    "pen holder": 0.05,
    "folder": 0.3,
    "tape": 0.05,
    "scissors": 0.2,
    "disinfectant": 0.2,
    "clorox bottle": 0.2,
    "microwave oven": 0.5,
    "thermometer": 0.1,
    "speaker": 0.2,
    "surge protector": 0.3,
    "power adapter": 0.1,
    "smartboard": 1.8,
    "presentation remote": 0.1,
    "tablet holder": 0.15,
    "laser pointer": 0.2,
    "headset": 0.3,
    "television remote": 0.1,
    "audio system": 0.5,
    "air purifier": 0.5,
    "vacuum cleaner": 0.4,

    "glasses": 0.14,
    "sunglasses": 0.14,
    "coffee cup": 0.08,
    "mug": 0.1,
    "water bottle": 0.1,
    "sports bottle": 0.1,
    "thermo bottle": 0.08,
    "plastic cup": 0.07,
    "glass cup": 0.07,
    "paper cup": 0.06,
    "wine glass": 0.05,
    "beer glass": 0.06,
    "juice cup": 0.07,
    "to-go coffee cup": 0.1,
    "thermos": 0.1,
    "bottle": 0.09,
    "plastic bottle": 0.08,
    "glass bottle": 0.09,
    "water jug": 0.25,
    "wine bottle": 0.08,
    "soda bottle": 0.08,
    "ketchup bottle": 0.05,
    "hand sanitizer bottle": 0.05,
    "shampoo bottle": 0.07,
    "toothpaste tube": 0.05,
    "candle": 0.06,
    "tissue box": 0.23,
    "paper roll": 0.15,
    "salt shaker": 0.05,
    "pepper shaker": 0.05,
    "spoon": 0.02,
    "fork": 0.02,
    "knife": 0.02,
    "plate": 0.2,
    "bowl": 0.15,
    "napkin": 0.1,
    "tissue": 0.05,
    "paper towel roll": 0.25,
    "waste bin": 0.3
}


FOCAL_LENGTH = 800 

@app.route('/')
def index():
    return "Welcome to the Vision Guide!"

@app.route('/detect', methods=['POST'])
def detect_objects():
    file = request.files['image']
    image_bytes = file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Use YOLOv8 model for object detection
    results = model.predict(source=frame, imgsz=640, conf=0.5)

    output = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()  # (x1, y1, x2, y2)
            width_in_pixels = xyxy[2] - xyxy[0]

            if label in REAL_WIDTHS:
                real_width = REAL_WIDTHS[label]
                # Estimate distance based on the formula
                distance_m = (real_width * FOCAL_LENGTH) / width_in_pixels
                distance_m = round(distance_m, 2)  # round to 2 decimal places

                message = f"{label.capitalize()} detected at {distance_m} meters"
            else:
                message = f"{label.capitalize()} detected"

            output.append(message)

    return jsonify({"detections": output})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
