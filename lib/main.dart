import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart';
import 'dart:math' as math;

late List<CameraDescription> cameras;

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AI Camera Recognizer',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
        appBarTheme: AppBarTheme(
          backgroundColor: Colors.deepPurple[600],
          foregroundColor: Colors.white,
          elevation: 4,
          shadowColor: Colors.deepPurple.withValues(alpha: 0.5),
        ),
      ),
      home: const CameraScreen(),
    );
  }
}

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class Detection {
  final String label;
  final double confidence;
  final Rect boundingBox;
  
  Detection({
    required this.label,
    required this.confidence,
    required this.boundingBox,
  });
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _cameraController;
  bool _isCameraInitialized = false;
  bool _isProcessing = false;
  List<Detection> _detections = [];
  Interpreter? _interpreter;
  List<String> _labels = [];
  int _frameCount = 0;
  int _dynamicFrameSkip = 3; // Dynamic frame skipping
  String? _errorMessage;
  bool _isModelLoaded = false;
  
  // Performance monitoring
  DateTime? _lastProcessTime;
  List<int> _processingTimes = [];
  static const int _maxProcessingTimesSamples = 10;
  
  // Camera switching
  int _selectedCameraIndex = 0;
  bool _isSwitchingCamera = false;

  @override
  void initState() {
    super.initState();
    _requestCameraPermission();
    _loadModel();
    _loadLabels();
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset(
          'assets/models/detect.tflite');
      setState(() {
        _isModelLoaded = true;
        _errorMessage = null;
      });
    } catch (e) {
      setState(() {
        _errorMessage = 'Failed to load AI model: $e';
      });
      debugPrint('Failed to load model: $e');
    }
  }

  Future<void> _loadLabels() async {
    try {
      final labelData = await rootBundle.loadString('assets/labels/labelmap.txt');
      _labels = labelData.split('\n').where((label) => label.isNotEmpty).toList();
    } catch (e) {
      debugPrint('Failed to load labels: $e');
    }
  }

  Future<void> _requestCameraPermission() async {
    final status = await Permission.camera.request();
    
    if (status == PermissionStatus.granted) {
      _initializeCamera();
    } else if (status == PermissionStatus.denied) {
      _showPermissionDialog();
    } else if (status == PermissionStatus.permanentlyDenied) {
      _showSettingsDialog();
    }
  }

  void _showPermissionDialog() {
    showDialog(
      context: context,
      builder: (BuildContext context) => AlertDialog(
        title: const Text('Camera Permission Required'),
        content: const Text(
            'This app needs camera access to recognize objects. Please grant camera permission.'),
        actions: <Widget>[
          TextButton(
            onPressed: () {
              Navigator.of(context).pop();
            },
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () {
              Navigator.of(context).pop();
              _requestCameraPermission();
            },
            child: const Text('Retry'),
          ),
        ],
      ),
    );
  }

  void _showSettingsDialog() {
    showDialog(
      context: context,
      builder: (BuildContext context) => AlertDialog(
        title: const Text('Camera Permission Denied'),
        content: const Text(
            'Camera permission has been permanently denied. Please enable it from app settings.'),
        actions: <Widget>[
          TextButton(
            onPressed: () {
              Navigator.of(context).pop();
            },
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () {
              Navigator.of(context).pop();
              openAppSettings();
            },
            child: const Text('Open Settings'),
          ),
        ],
      ),
    );
  }

  Future<void> _initializeCamera([int? cameraIndex]) async {
    if (cameras.isEmpty) {
      debugPrint('No cameras available');
      return;
    }

    final selectedCamera = cameraIndex ?? _selectedCameraIndex;
    if (selectedCamera >= cameras.length) {
      debugPrint('Camera index out of range');
      return;
    }

    _cameraController = CameraController(
      cameras[selectedCamera],
      ResolutionPreset.medium,
      enableAudio: false,
    );

    try {
      await _cameraController!.initialize();
      setState(() {
        _isCameraInitialized = true;
      });
      _startImageStream();
    } catch (e) {
      debugPrint('Error initializing camera: $e');
    }
  }

  void _startImageStream() {
    if (_cameraController != null && _cameraController!.value.isInitialized) {
      _cameraController!.startImageStream((CameraImage image) {
        _frameCount++;
        if (!_isProcessing && _frameCount % _dynamicFrameSkip == 0) {
          _isProcessing = true;
          _processImage(image);
        }
      });
    }
  }

  Future<void> _switchCamera() async {
    if (cameras.length <= 1 || _isSwitchingCamera) return;
    
    setState(() {
      _isSwitchingCamera = true;
      _detections.clear(); // Clear previous detections
    });

    try {
      // Stop current camera
      await _cameraController?.dispose();
      
      // Switch to next camera
      _selectedCameraIndex = (_selectedCameraIndex + 1) % cameras.length;
      
      // Initialize new camera
      await _initializeCamera(_selectedCameraIndex);
      
    } catch (e) {
      debugPrint('Error switching camera: $e');
    } finally {
      setState(() {
        _isSwitchingCamera = false;
      });
    }
  }

  void _adaptiveFrameSkipping(int processingTimeMs) {
    // Add processing time to samples
    _processingTimes.add(processingTimeMs);
    if (_processingTimes.length > _maxProcessingTimesSamples) {
      _processingTimes.removeAt(0);
    }

    // Calculate average processing time
    if (_processingTimes.length >= 5) {
      int avgProcessingTime = _processingTimes.reduce((a, b) => a + b) ~/ _processingTimes.length;
      
      // Adaptive logic based on performance
      if (avgProcessingTime > 800) {
        // Very slow device: skip more frames
        _dynamicFrameSkip = math.min(_dynamicFrameSkip + 1, 8);
      } else if (avgProcessingTime > 400) {
        // Medium performance: moderate skipping
        _dynamicFrameSkip = math.max(_dynamicFrameSkip, 4);
      } else if (avgProcessingTime < 200) {
        // Fast device: can process more frames
        _dynamicFrameSkip = math.max(_dynamicFrameSkip - 1, 2);
      } else if (avgProcessingTime < 100) {
        // Very fast device: minimal skipping
        _dynamicFrameSkip = 1;
      }
      
      debugPrint('Avg processing: ${avgProcessingTime}ms, Frame skip: $_dynamicFrameSkip');
    }
  }

  Future<void> _processImage(CameraImage image) async {
    if (_interpreter == null || _labels.isEmpty) {
      _isProcessing = false;
      return;
    }

    final startTime = DateTime.now();
    
    try {
      final convertedImage = _convertCameraImage(image);
      if (convertedImage == null) {
        _isProcessing = false;
        return;
      }

      var input = _preprocessImage(convertedImage);
      
      // SSD MobileNet outputs: [1,10,4] for locations, [1,10] for classes and scores, [1] for count
      var outputLocations = List.generate(1, (i) => List.generate(10, (j) => List.filled(4, 0.0)));
      var outputClasses = List.generate(1, (i) => List.filled(10, 0.0));
      var outputScores = List.generate(1, (i) => List.filled(10, 0.0));
      var outputCount = List.filled(1, 0.0);

      var outputs = {
        0: outputLocations,
        1: outputClasses,
        2: outputScores,
        3: outputCount,
      };

      // Use input directly as Uint8List for quantized model
      _interpreter!.runForMultipleInputs([input], outputs);
      
      List<Detection> detections = [];
      int numDetections = outputCount[0].toInt();
      
      for (int i = 0; i < math.min(numDetections, 10); i++) {
        double score = outputScores[0][i];
        if (score > 0.5) {
          int classId = outputClasses[0][i].toInt();
          if (classId >= 0 && classId < _labels.length) {
            String label = _labels[classId];
            if (label != '???' && label.isNotEmpty) {
              // Locations are [top, left, bottom, right] normalized to [0,1]
              double top = outputLocations[0][i][0];
              double left = outputLocations[0][i][1];
              double bottom = outputLocations[0][i][2];
              double right = outputLocations[0][i][3];
              
              Rect boundingBox = Rect.fromLTRB(left, top, right, bottom);
              
              detections.add(Detection(
                label: label,
                confidence: score,
                boundingBox: boundingBox,
              ));
            }
          }
        }
      }
      
      setState(() {
        _detections = detections;
      });

      // Calculate processing time and adapt frame skipping
      final processingTime = DateTime.now().difference(startTime).inMilliseconds;
      _adaptiveFrameSkipping(processingTime);

      await Future.delayed(const Duration(milliseconds: 50));
      _isProcessing = false;
    } catch (e) {
      debugPrint('Error processing image: $e');
      _isProcessing = false;
    }
  }

  img.Image? _convertCameraImage(CameraImage cameraImage) {
    try {
      final int width = cameraImage.width;
      final int height = cameraImage.height;
      
      final img.Image image = img.Image(width: width, height: height);
      
      final Uint8List yPlane = cameraImage.planes[0].bytes;
      
      for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
          final int pixel = yPlane[y * width + x];
          image.setPixel(x, y, img.ColorRgb8(pixel, pixel, pixel));
        }
      }
      
      return image;
    } catch (e) {
      debugPrint('Error converting camera image: $e');
      return null;
    }
  }

  Uint8List _preprocessImage(img.Image image) {
    img.Image resized = img.copyResize(image, width: 300, height: 300);
    
    var input = Uint8List(1 * 300 * 300 * 3);
    int index = 0;
    
    for (int y = 0; y < 300; y++) {
      for (int x = 0; x < 300; x++) {
        img.Pixel pixel = resized.getPixel(x, y);
        input[index++] = pixel.r.toInt();
        input[index++] = pixel.g.toInt();
        input[index++] = pixel.b.toInt();
      }
    }
    
    return input;
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _interpreter?.close();
    super.dispose();
  }

  Widget _buildBoundingBoxes() {
    if (_detections.isEmpty || !_isCameraInitialized || _cameraController == null) {
      return const SizedBox();
    }
    
    return LayoutBuilder(
      builder: (context, constraints) {
        final screenWidth = constraints.maxWidth;
        final screenHeight = constraints.maxHeight;
        
        return Stack(
          children: _detections.map((detection) {
            // Convert normalized coordinates to screen coordinates
            final left = detection.boundingBox.left * screenWidth;
            final top = detection.boundingBox.top * screenHeight;
            final width = (detection.boundingBox.right - detection.boundingBox.left) * screenWidth;
            final height = (detection.boundingBox.bottom - detection.boundingBox.top) * screenHeight;
            
            // Choose color based on confidence
            Color boxColor = detection.confidence > 0.8
                ? Colors.green
                : detection.confidence > 0.6
                    ? Colors.orange
                    : Colors.red;
                    
            return Positioned(
              left: left,
              top: top,
              child: Container(
                width: width,
                height: height,
                decoration: BoxDecoration(
                  border: Border.all(
                    color: boxColor,
                    width: 3.0,
                  ),
                  borderRadius: BorderRadius.circular(8),
                  color: boxColor.withValues(alpha: 0.15),
                  boxShadow: [
                    BoxShadow(
                      color: boxColor.withValues(alpha: 0.3),
                      blurRadius: 8,
                      spreadRadius: 1,
                    ),
                  ],
                ),
                child: Stack(
                  children: [
                    // Label background
                    Positioned(
                      top: -2,
                      left: -2,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                        decoration: BoxDecoration(
                          color: boxColor,
                          borderRadius: BorderRadius.circular(8),
                          boxShadow: [
                            BoxShadow(
                              color: Colors.black.withValues(alpha: 0.3),
                              blurRadius: 4,
                              offset: const Offset(0, 2),
                            ),
                          ],
                        ),
                        child: Text(
                          '${detection.label} ${(detection.confidence * 100).toInt()}%',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            );
          }).toList(),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.camera_alt, size: 24),
            SizedBox(width: 8),
            Text('AI Object Detection', style: TextStyle(fontWeight: FontWeight.w600)),
          ],
        ),
        centerTitle: true,
      ),
      floatingActionButton: cameras.length > 1 && _isCameraInitialized
          ? FloatingActionButton(
              onPressed: _isSwitchingCamera ? null : _switchCamera,
              backgroundColor: _isSwitchingCamera 
                  ? Colors.grey[300] 
                  : Theme.of(context).colorScheme.secondary,
              child: _isSwitchingCamera
                  ? SizedBox(
                      width: 20,
                      height: 20,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        valueColor: AlwaysStoppedAnimation<Color>(Colors.grey[600]!),
                      ),
                    )
                  : Icon(
                      _selectedCameraIndex == 0 
                          ? Icons.camera_front 
                          : Icons.camera_rear,
                      color: Colors.white,
                    ),
            )
          : null,
      floatingActionButtonLocation: FloatingActionButtonLocation.endTop,
      body: Stack(
        children: [
          if (_isCameraInitialized && _cameraController != null)
            SizedBox.expand(
              child: AspectRatio(
                aspectRatio: _cameraController!.value.aspectRatio,
                child: CameraPreview(_cameraController!),
              ),
            )
          else
            Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  if (_errorMessage != null) ...[
                    Icon(
                      Icons.error_outline,
                      size: 64,
                      color: Colors.red[400],
                    ),
                    const SizedBox(height: 20),
                    Container(
                      margin: const EdgeInsets.symmetric(horizontal: 40),
                      padding: const EdgeInsets.all(20),
                      decoration: BoxDecoration(
                        color: Colors.red[50],
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(color: Colors.red[200]!),
                      ),
                      child: Text(
                        _errorMessage!,
                        textAlign: TextAlign.center,
                        style: TextStyle(
                          color: Colors.red[700],
                          fontSize: 16,
                        ),
                      ),
                    ),
                    const SizedBox(height: 20),
                    ElevatedButton(
                      onPressed: () {
                        setState(() {
                          _errorMessage = null;
                        });
                        _requestCameraPermission();
                        _loadModel();
                        _loadLabels();
                      },
                      child: const Text('Retry'),
                    ),
                  ] else ...[
                    const CircularProgressIndicator(),
                    const SizedBox(height: 20),
                    Text(
                      _isModelLoaded
                          ? 'Initializing camera...'
                          : 'Loading AI model...',
                      style: const TextStyle(fontSize: 16),
                    ),
                    if (_isModelLoaded)
                      Container(
                        margin: const EdgeInsets.only(top: 10),
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                        decoration: BoxDecoration(
                          color: Colors.green[100],
                          borderRadius: BorderRadius.circular(20),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(Icons.check_circle, color: Colors.green[600], size: 16),
                            const SizedBox(width: 6),
                            Text(
                              'AI Model Ready',
                              style: TextStyle(
                                color: Colors.green[700],
                                fontSize: 12,
                              ),
                            ),
                          ],
                        ),
                      ),
                  ],
                ],
              ),
            ),
          // Bounding boxes overlay
          if (_isCameraInitialized && _cameraController != null)
            _buildBoundingBoxes(),
          // Detection info at bottom
          Positioned(
            bottom: 0,
            left: 0,
            right: 0,
            child: Container(
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.bottomCenter,
                  end: Alignment.topCenter,
                  colors: [
                    Colors.black.withValues(alpha: 0.8),
                    Colors.black.withValues(alpha: 0.0),
                  ],
                ),
              ),
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 15),
                decoration: BoxDecoration(
                  color: Colors.white.withValues(alpha: 0.95),
                  borderRadius: BorderRadius.circular(20),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withValues(alpha: 0.2),
                      blurRadius: 15,
                      offset: const Offset(0, -5),
                    ),
                  ],
                  border: Border.all(
                    color: Colors.white.withValues(alpha: 0.3),
                    width: 1,
                  ),
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        if (_isProcessing) ...[
                          SizedBox(
                            width: 16,
                            height: 16,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              valueColor: AlwaysStoppedAnimation<Color>(Colors.deepPurple[400]!),
                            ),
                          ),
                          const SizedBox(width: 8),
                        ],
                        Expanded(
                          child: Column(
                            children: [
                              Text(
                                _detections.isEmpty
                                    ? (_isProcessing ? 'Analyzing...' : 'Point camera at objects')
                                    : '${_detections.length} object${_detections.length == 1 ? '' : 's'} detected',
                                style: const TextStyle(
                                  fontSize: 20,
                                  fontWeight: FontWeight.bold,
                                  color: Colors.black87,
                                ),
                                textAlign: TextAlign.center,
                              ),
                              if (_processingTimes.isNotEmpty) ...[
                                const SizedBox(height: 4),
                                Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                                  decoration: BoxDecoration(
                                    color: _dynamicFrameSkip <= 2 ? Colors.green[100] : 
                                           _dynamicFrameSkip <= 4 ? Colors.orange[100] : Colors.red[100],
                                    borderRadius: BorderRadius.circular(12),
                                  ),
                                  child: Text(
                                    '${(_processingTimes.reduce((a, b) => a + b) / _processingTimes.length).round()}ms • Skip $_dynamicFrameSkip',
                                    style: TextStyle(
                                      fontSize: 10,
                                      color: _dynamicFrameSkip <= 2 ? Colors.green[700] : 
                                             _dynamicFrameSkip <= 4 ? Colors.orange[700] : Colors.red[700],
                                      fontWeight: FontWeight.w500,
                                    ),
                                  ),
                                ),
                              ],
                            ],
                          ),
                        ),
                      ],
                    ),
                    if (_detections.isNotEmpty) ...[
                      const SizedBox(height: 8),
                      SizedBox(
                        height: 60,
                        child: ListView.builder(
                          scrollDirection: Axis.horizontal,
                          itemCount: _detections.length,
                          itemBuilder: (context, index) {
                            final detection = _detections[index];
                            return Container(
                              margin: const EdgeInsets.only(right: 8),
                              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                              decoration: BoxDecoration(
                                color: detection.confidence > 0.8
                                    ? Colors.green.withValues(alpha: 0.2)
                                    : detection.confidence > 0.6
                                        ? Colors.orange.withValues(alpha: 0.2)
                                        : Colors.red.withValues(alpha: 0.2),
                                borderRadius: BorderRadius.circular(8),
                                border: Border.all(
                                  color: detection.confidence > 0.8
                                      ? Colors.green
                                      : detection.confidence > 0.6
                                          ? Colors.orange
                                          : Colors.red,
                                ),
                              ),
                              child: Column(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Text(
                                    detection.label,
                                    style: const TextStyle(
                                      fontSize: 12,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                  Text(
                                    '${(detection.confidence * 100).toInt()}%',
                                    style: TextStyle(
                                      fontSize: 10,
                                      color: Colors.grey[600],
                                    ),
                                  ),
                                ],
                              ),
                            );
                          },
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}