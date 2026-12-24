# Vehicle Counting System

This project is about detecting and counting vehicles in a video using Python and computer vision.

I have used YOLO11 for detecting vehicles, OpenCV for processing video frames, and BoT-SORT for tracking vehicles across frames.

## What the Project Does

- Detects cars, bikes, buses and trucks.
- Tracks vehicles using unique IDs.
- Counts vehicles when they cross a fixed line.
- Keeps separate counts for vehicles moving in different directions.
- Displays the vehicle count on the video.

## Tools and Technologies

- Python
- YOLO11
- OpenCV
- BoT-SORT
- NumPy

## How to Run

1. Clone this repository.
2. Install the required libraries:

   pip install -r requirements.txt

3. Download the YOLO11 model weights and keep the file in the project folder.
4. Run the Python file:

   python vehiclec.py

## Project Purpose

I built this project to understand how object detection and object tracking work together in a real-time computer vision application.