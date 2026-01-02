from ultralytics import YOLO
import cv2 as cv
import numpy as np
import cvzone
import math
from sort_traker import Sort

# YOLO model
model = YOLO('yolov8n.pt')

# Class names
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush", "pen"]

# Mask
mask = cv.imread("your masked photo")

# Tracker
traker = Sort(max_age=20, min_hits=2, iou_threshold=0.3)

# Counting line limits
line_y = 325
line_x1, line_x2 = 95, 525
offset = 10

# Counters
total_count = 0
already_counted = set()

# Video capture
cap = cv.VideoCapture("your video /camera num")
cap.set(3, 1280)
cap.set(4, 720)

prev_positions = {}
vehicle_speed={}



while True:
    success, img = cap.read()
    if not success:
        break

    img = cv.resize(img, (640, 360))
    mask2 = cv.resize(mask, (640, 360))
    imgregion = cv.bitwise_and(img, mask2)

    # YOLO inference
    result = model(imgregion, stream=True)
    detection = np.empty((0,5))

    for r in result:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w//2, y1 + h//2

            cls = int(box.cls[0])
            currentcls = classNames[cls]
            conf = float(box.conf[0])

            if currentcls in ['car','truck','bus','motorbike'] and conf > 0.3:
                detection = np.vstack((detection, [x1, y1, x2, y2, conf]))

            # Draw detection bbox
            bbox = int(x1), int(y1), int(w), int(h)
            cvzone.cornerRect(img, bbox, l=9, rt=5, colorR=(255,0,255))
            cv.circle(img, (cx, cy), 2, (255,0,255), cv.FILLED)

    # Update tracker
    resultstraker = traker.update(detection)

    # Draw counting line
    cv.line(img, (line_x1, line_y), (line_x2, line_y), (150,250,200), thickness=8)
    cv.line(imgregion, (line_x1, line_y), (line_x2, line_y), (150,250,200), thickness=8)

    
    


    # Loop through tracked objects for counting
    for result in resultstraker:
        x1, y1, x2, y2, track_id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cx, cy = (x1 + x2)//2, (y1 + y2)//2

        if track_id not in already_counted and line_y - offset < cy < line_y + offset:
            total_count += 1
            already_counted.add(track_id)
        
        #update per frame
        if track_id in prev_positions:
            prev_x,prev_y=prev_positions[track_id]
            distance=math.hypot(cx-prev_x,cy-prev_y)
            speed = distance
            vehicle_speed[track_id]=speed
        else:
            speed = 0

        
        vehicle_speed[track_id]=speed

        prev_positions[track_id]=(cx,cy)

        # Draw tracked bbox and ID
        w, h = x2 - x1, y2 - y1
        bbox = int(x1), int(y1), int(w), int(h)
        cvzone.cornerRect(img, bbox, l=9, rt=2, colorR=(255,0,0))
        cvzone.putTextRect(img, f'{int(track_id)}', (x1,y1-30), scale=0.6, thickness=1)
        cvzone.putTextRect(img, f'Speed: {int(vehicle_speed[track_id])}',(max(0,x1), max(40,y1-10)), scale=0.6, thickness=1)
    # Display total count
    
    cvzone.putTextRect(img, f'vehicle_count: {total_count}', (50,50))

    cv.imshow("Yolo", img)
    cv.imshow("Yolo2", imgregion)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
