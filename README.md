# Vehicle Detection & Counting System

A **real-time vehicle detection, tracking, and counting system** using **YOLOv8**, **SORT tracker**, and **OpenCV**. This project can detect cars, trucks, buses, and motorbikes, track their movements, estimate speed, and count vehicles crossing a predefined line.  

---

## Features

- Detects vehicles using **YOLOv8** (car, truck, bus, motorbike)  
- Tracks vehicles using **SORT tracker**  
- Counts vehicles crossing a predefined line  
- Estimates **vehicle speed** based on frame-to-frame movement  
- Supports **masking** to focus detection on specific regions  
- Provides **visual feedback** with bounding boxes, IDs, speed, and total count  

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/vehicle-detection-counting.git
cd vehicle-detection-counting
Install required Python libraries:

pip install ultralytics opencv-python numpy cvzone
Run the Python script:

python vehicle_counting.py(add your own masking photo and video)
