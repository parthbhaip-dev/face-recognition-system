# Face Recognition System

AI-based face recognition system using OpenCV and ONNX Runtime.

## Features
- Real-time face detection
- Face recognition using deep learning

## Requirements
- Python
- OpenCV
- ONNX Runtime

## Download Models

Download required model files:

- FaceNet ONNX:
https://github.com/onnx/models

- OpenCV Face Detector:
https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector

Place the downloaded files in the project folder:
- faceNet.onnx
- res10_300x300_ssd_iter_140000.caffemodel

## How to Run

pip install -r requirements.txt  
python face_recognition.py