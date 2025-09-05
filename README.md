# AI Camera Object Detection App

A Flutter application that uses TensorFlow Lite for real-time object detection through the device camera.

## Features
- Real-time Object Detection with SSD MobileNet
- 90+ Object Classes from COCO dataset
- Bounding Box Visualization with confidence scores
- Cross-Platform (Android & iOS)
- Performance Optimized (processes every 3rd frame)
- Modern UI with Material Design 3

## Installation
1. Clone this repository
2. Run `flutter pub get`
3. Connect device and run `flutter run`

## Technical Details
- Framework: Flutter 3.9+
- AI Model: TensorFlow Lite SSD MobileNet
- Key Dependencies: camera, tflite_flutter, permission_handler, image
