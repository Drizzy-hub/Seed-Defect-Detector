Mobile Deployment Options                                                             
  Export Formats (Already Supported)                                                 
  
  The engine/exporter.py supports these mobile-friendly formats:
  ┌──────────┬────────────────┬─────────────────────────────────┐
  │  Format  │    Platform    │             Command             │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ TFLite   │ Android, iOS   │ model.export(format='tflite')   │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ CoreML   │ iOS/macOS      │ model.export(format='coreml')   │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ ONNX     │ Cross-platform │ model.export(format='onnx')     │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ TensorRT │ NVIDIA Jetson  │ model.export(format='engine')   │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ NCNN     │ Android (C++)  │ model.export(format='ncnn')     │
  ├──────────┼────────────────┼─────────────────────────────────┤
  │ OpenVINO │ Intel devices  │ model.export(format='openvino') │
  └──────────┴────────────────┴─────────────────────────────────┘
  Quick Export Example

  from ultralytics import YOLO

  model = YOLO('best.pt')

  # For Android (TFLite)
  model.export(format='tflite', imgsz=640, int8=True)  # Quantized for speed

  # For iOS (CoreML)
  model.export(format='coreml', imgsz=640, nms=True)

  # For cross-platform (ONNX)
  model.export(format='onnx', imgsz=640, simplify=True)

  ---
  Mobile Framework Options

  Option 1: Flutter + TFLite (Cross-Platform) ✓ Recommended

  ┌─────────────────────────────────────────┐
  │            Flutter App                   │
  ├─────────────────────────────────────────┤
  │  Camera → tflite_flutter → Results UI   │
  │                                         │
  │  Packages:                              │
  │  • tflite_flutter                       │
  │  • camera                               │
  │  • image                                │
  └─────────────────────────────────────────┘

  Pros: Single codebase for iOS + Android, good community support
  Cons: Slightly more latency than native

  Option 2: Native Android (Kotlin/Java)

  ┌─────────────────────────────────────────┐
  │          Android App                     │
  ├─────────────────────────────────────────┤
  │  CameraX → TFLite Interpreter → UI      │
  │                                         │
  │  Dependencies:                          │
  │  • org.tensorflow:tensorflow-lite       │
  │  • tensorflow-lite-gpu (GPU delegate)   │
  │  • tensorflow-lite-support              │
  └─────────────────────────────────────────┘

  Pros: Best Android performance, GPU acceleration
  Cons: Android only

  Option 3: Native iOS (Swift)

  ┌─────────────────────────────────────────┐
  │            iOS App                       │
  ├─────────────────────────────────────────┤
  │  AVFoundation → CoreML/Vision → UI      │
  │                                         │
  │  Frameworks:                            │
  │  • CoreML                               │
  │  • Vision                               │
  │  • AVFoundation                         │
  └─────────────────────────────────────────┘

  Pros: Best iOS performance, Neural Engine acceleration
  Cons: iOS only

  Option 4: React Native + ONNX Runtime

  ┌─────────────────────────────────────────┐
  │        React Native App                  │
  ├─────────────────────────────────────────┤
  │  Camera → onnxruntime-react-native → UI │
  └─────────────────────────────────────────┘

  Pros: Cross-platform, JavaScript ecosystem
  Cons: More complex setup, slightly lower performance

  ---
  Optimization for Mobile

  Model Size Reduction
  ┌───────────────────────┬─────────────────┬─────────────────────┐
  │       Technique       │ Size Reduction  │   Accuracy Impact   │
  ├───────────────────────┼─────────────────┼─────────────────────┤
  │ INT8 Quantization     │ ~4x smaller     │ 1-3% drop           │
  ├───────────────────────┼─────────────────┼─────────────────────┤
  │ FP16 (Half precision) │ ~2x smaller     │ <1% drop            │
  ├───────────────────────┼─────────────────┼─────────────────────┤
  │ Pruning               │ 2-10x smaller   │ Varies              │
  ├───────────────────────┼─────────────────┼─────────────────────┤
  │ Use YOLOv8n (nano)    │ Base is smaller │ ~5% drop vs YOLOv8s │
  └───────────────────────┴─────────────────┴─────────────────────┘
  # Export with INT8 quantization
  model.export(format='tflite', int8=True, data='data.yaml')

  # Export with FP16
  model.export(format='tflite', half=True)

  # Use smaller model variant
  model_nano = YOLO('yolov8n.pt')
  model_nano.train(data='data.yaml', epochs=300)
  model_nano.export(format='tflite', int8=True)

  Expected Mobile Performance
  ┌───────────────────┬──────────────┬────────────┬────────────────┐
  │      Device       │    Model     │ Resolution │ FPS (estimate) │
  ├───────────────────┼──────────────┼────────────┼────────────────┤
  │ iPhone 14+        │ CoreML (ANE) │ 640×640    │ 30-60 FPS      │
  ├───────────────────┼──────────────┼────────────┼────────────────┤
  │ iPhone 12         │ CoreML       │ 640×640    │ 20-30 FPS      │
  ├───────────────────┼──────────────┼────────────┼────────────────┤
  │ Pixel 7+          │ TFLite (GPU) │ 640×640    │ 25-40 FPS      │
  ├───────────────────┼──────────────┼────────────┼────────────────┤
  │ Mid-range Android │ TFLite (CPU) │ 320×320    │ 10-15 FPS      │
  └───────────────────┴──────────────┴────────────┴────────────────┘
  ---
  Architecture for PhD + Mobile

  For research credibility with practical deployment:

  ┌─────────────────────────────────────────────────────────────┐
  │                   Research Pipeline                          │
  ├─────────────────────────────────────────────────────────────┤
  │                                                             │
  │  Training (PC/Server)          Deployment (Mobile)          │
  │  ┌─────────────────┐           ┌─────────────────┐         │
  │  │ Full Model      │           │ Optimized Model │         │
  │  │ • YOLOv8s/m     │  ──────►  │ • YOLOv8n       │         │
  │  │ • Float32       │  Export   │ • INT8/FP16     │         │
  │  │ • All defects   │           │ • Pruned        │         │
  │  └─────────────────┘           └─────────────────┘         │
  │         │                              │                    │
  │         ▼                              ▼                    │
  │  ┌─────────────────┐           ┌─────────────────┐         │
  │  │ Research Metrics│           │ Mobile Metrics  │         │
  │  │ • mAP, F1       │           │ • FPS, latency  │         │
  │  │ • Per-class AP  │           │ • Memory usage  │         │
  │  │ • Ablations     │           │ • Battery drain │         │
  │  └─────────────────┘           └─────────────────┘         │
  │                                                             │
  └─────────────────────────────────────────────────────────────┘

  ---
  PhD Publication Angle: Edge Deployment

  This adds another publication opportunity:

  Title idea: "Efficient On-Device Seed Defect Detection: Balancing Accuracy and     
  Latency for Mobile Agricultural Applications"

  Research contributions:
  1. Knowledge distillation from large model to mobile model
  2. Neural Architecture Search (NAS) for seed-specific mobile networks
  3. Accuracy-latency Pareto analysis across devices
  4. Real-world field testing with farmers (user study)

  ---
  Quick Start: Export for Mobile

  from ultralytics import YOLO

  # Load your trained model
  model = YOLO('best.pt')

  # Export for Android (TFLite with INT8)
  model.export(
      format='tflite',
      imgsz=640,
      int8=True,
      data='models/yolo/data.yaml'  # Needed for calibration
  )

  # Export for iOS (CoreML)
  model.export(
      format='coreml',
      imgsz=640,
      nms=True,  # Include NMS in model
      half=True  # FP16 for Neural Engine
  )

  Output files:
  - best_saved_model/best_int8.tflite → Android
  - best.mlpackage → iOS

  ---
  Recommendation

  For PhD research with mobile deployment:

  1. Train full model (YOLOv8s/m) for maximum accuracy → publish research results    
  2. Knowledge distillation to YOLOv8n → study accuracy-efficiency tradeoffs
  3. Export to TFLite + CoreML → demonstrate practical deployment
  4. Build Flutter app → single codebase for both platforms
  5. Field study → validate with real users, another publication
