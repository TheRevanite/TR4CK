# TR4CK - Real-Time Object Tracking System

TR4CK is a computer vision system that combines YOLO object detection with custom tracking algorithms to track multiple objects in video streams. The system uses appearance-based features and IoU matching to maintain object identities across frames.

## Features

- **Real-time object detection** using YOLOv8
- **Multi-object tracking** with persistent IDs
- **Appearance-based re-identification** using ResNet50 features
- **Memory persistence** - tracks are saved to disk and survive restarts
- **Automatic cleanup** - removes inactive tracks after configurable timeout
- **Visual feedback** with bounding boxes and track IDs

## Project Structure

```
TR4CK/
├── main.py                 # Main application entry point
├── requirements.txt        # Python dependencies
├── yolov8n.pt              # YOLOv8 model weights
├── assets/                 # Sample video file
├── detector/
│   └── yolo_detector.py    # YOLO detection wrapper
├── tracker/
│   ├── tracker.py          # Main tracking logic
│   ├── appearance_model.py # ResNet50 feature extraction
│   └── track_memory.py     # Memory management for tracks
├── utils/
│   ├── drawing.py          # Visualization utilities
│   └── helpers.py          # Helper functions (IoU, ID generation)
└── memory/                 # Persistent track storage (JSON files)
```

## Installation

1. **Clone or download the project:**
   ```bash
   git clone https://github.com/meghmavani/TR4CK.git
   cd TR4CK
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download YOLOv8 model** (if not included):
   ```bash
   # The yolov8n.pt file should be in the root directory
   # It will be automatically downloaded by ultralytics if missing
   ```

## Usage

### Basic Usage

Run the tracker on the sample video:

```bash
python main.py
```

### Custom Video

To use your own video file, modify the `video_path` variable in `main.py`:

```python
video_path = 'path/to/your/video.mp4'
```

### Controls

- Press `q` to quit the application
- The system will display bounding boxes around detected objects with their track IDs

## How It Works

### 1. Detection
- Uses YOLOv8 for object detection
- Extracts bounding boxes, confidence scores, and class labels

### 2. Tracking
- **IoU Matching**: Associates detections with existing tracks using Intersection over Union
- **Appearance Features**: Extracts ResNet50 features for re-identification
- **Memory Persistence**: Saves track information to JSON files in the `memory/` directory

### 3. Memory Management
- Each tracked object gets a unique ID and JSON file
- Tracks are automatically deleted after 5 frames of inactivity
- Memory survives application restarts

### 4. Visualization
- Draws green bounding boxes around tracked objects
- Displays track IDs as "Object #ID"

## Configuration

### Tracking Parameters

You can modify these parameters in the respective files:

**Tracker Settings** (`tracker/tracker.py`):
- `EXPIRY_FRAMES = 5` - Frames before deleting inactive tracks
- IoU threshold: `0.5` - Minimum IoU for track association

**Appearance Model** (`tracker/appearance_model.py`):
- Feature similarity threshold: `0.25`
- Input size for appearance features: `(128, 64)`

**Detection** (`detector/yolo_detector.py`):
- Model: `yolov8n.pt` (can be changed to other YOLO variants)

## Memory Format

Each tracked object is stored as a JSON file in the `memory/` directory:

```json
{
  "id": "20",
  "cls": 7,
  "bbox": [1086, 0, 1207, 111],
  "last_seen_frame": 274
}
```

- `id`: Unique track identifier
- `cls`: YOLO class ID
- `bbox`: Bounding box coordinates [x1, y1, x2, y2]
- `last_seen_frame`: Last frame where object was detected

## Dependencies

- `ultralytics>=8.0.0` - YOLOv8 implementation
- `torch>=2.0.0` - PyTorch framework
- `torchvision>=0.15.0` - Computer vision utilities
- `opencv-python>=4.5.0` - Computer vision library
- `numpy>=1.23.0` - Numerical computing

## System Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for real-time performance)
- Sufficient disk space for video files and model weights

## Troubleshooting

### Common Issues

1. **Module not found errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **CUDA out of memory**: Reduce batch size or use CPU-only mode
   ```python
   # In detector/yolo_detector.py, add device parameter
   self.model = YOLO(model_name).to('cpu')
   ```

3. **Video not opening**: Check video file path and codec compatibility

4. **Poor tracking performance**: 
   - Adjust IoU threshold in `tracker.py`
   - Modify appearance similarity threshold in `track_memory.py`

## Performance Notes

- The system is designed for real-time processing but performance depends on:
  - Hardware capabilities (GPU vs CPU)
  - Video resolution and frame rate
  - Number of objects being tracked
  - YOLO model size (n/s/m/l/x variants)

## Future Improvements

- [ ] Add Kalman filter for motion prediction
- [ ] Implement deep SORT algorithm
- [ ] Add configuration file for parameters
- [ ] Support for multiple video inputs
- [ ] Web interface for monitoring
- [ ] Export tracking results to various formats

## License

This project is open source. Please check individual dependency licenses for commercial use.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## Author

Created as part of Neuromorphic Vision research project.
