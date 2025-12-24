"""FastAPI backend for deepfake detection inference and file management.
Serves detection endpoints, manages file uploads, and schedules cleanup tasks.

Note: On Windows, some package combinations can trigger
"OMP: Error #15 ... libiomp5md.dll already initialized".
We set a standard workaround env var before importing torch/cv2.
"""

import os

# Must be set before importing torch/torchvision/opencv.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import torch
import torch.nn.functional as F
import torchvision.models as models
from pathlib import Path
import numpy as np
from datetime import datetime
import time
import asyncio
try:
    from apscheduler.schedulers.background import BackgroundScheduler
except ModuleNotFoundError:  # optional dependency
    BackgroundScheduler = None
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from database import DeepfakeDatabase

# Configuration (use stable absolute paths)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(BASE_DIR / 'ml' / 'checkpoints' / 'efficientnet_best.pth')
UPLOADS_DIR = str(BASE_DIR / 'uploads')
DB_PATH = str(BASE_DIR / 'deepfake_detection.db')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = (224, 224)
CLEANUP_INTERVAL_MINUTES = 10


# Pydantic models
class DetectionResult(BaseModel):
    file_name: str
    file_type: str
    is_deepfake: bool
    confidence: float
    real_confidence: float
    fake_confidence: float
    processing_time: float
    num_frames_analyzed: int = None


class DatabaseStats(BaseModel):
    total_detections: int
    total_deepfakes: int
    avg_confidence: float
    pending_files: int


class DetectionHistory(BaseModel):
    detections: list


# Initialize app and database
app = FastAPI(title="Deepfake Detection API", version="1.0.0")
db = DeepfakeDatabase(DB_PATH)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create uploads directory
Path(UPLOADS_DIR).mkdir(parents=True, exist_ok=True)


class DeepfakeInference:
    """
    Inference engine for deepfake detection.
    """
    
    def __init__(self, model_path, device=DEVICE):
        """
        Initialize inference model.
        
        Args:
            model_path (str): Path to trained model checkpoint
            device (torch.device): Device to run inference on
        """
        self.device = device
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _load_model(self, model_path):
        """
        Load pre-trained EfficientNet-B0 model.
        
        Args:
            model_path (str): Path to checkpoint
            
        Returns:
            torch.nn.Module: Loaded model
        """
        # Load pre-trained model
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        
        # Replace final layer
        num_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(num_features, 2)
        
        # Load checkpoint if it exists.
        # Supports either:
        # - raw state_dict (our training saves model.state_dict())
        # - dict containing 'model_state_dict'
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            except TypeError:
                checkpoint = torch.load(model_path, map_location=self.device)

            state_dict = checkpoint.get('model_state_dict') if isinstance(checkpoint, dict) else None
            if state_dict is None:
                state_dict = checkpoint

            model.load_state_dict(state_dict)
            print(f"Loaded model from {model_path}")
        else:
            print(f"Warning: Checkpoint {model_path} not found. Using pre-trained weights only.")
        
        model = model.to(self.device).float()
        return model
    
    def preprocess_image(self, image):
        """
        Preprocess image for model inference.
        
        Args:
            image (np.ndarray): Input image in BGR format
            
        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        # Resize
        image = cv2.resize(image, IMG_SIZE)
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize (keep float32; avoid implicit promotion to float64)
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        
        return image.to(self.device)
    
    def predict_image(self, image_path):
        """
        Predict on a single image.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            dict: Prediction results
        """
        start_time = time.time()
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Preprocess
        image_tensor = self.preprocess_image(image)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            real_conf, fake_conf = probabilities[0].cpu().numpy()
        
        processing_time = time.time() - start_time
        
        return {
            'is_deepfake': fake_conf > real_conf,
            'confidence': float(np.max([real_conf, fake_conf])),
            'real_confidence': float(real_conf),
            'fake_confidence': float(fake_conf),
            'processing_time': processing_time,
            'num_frames': 1
        }
    
    def predict_video(self, video_path, target_fps=1):
        """
        Predict on a video by sampling frames at a target FPS and averaging confidence.
        
        Args:
            video_path (str): Path to video file
            target_fps (int): Frames per second to sample (same step logic as training)
            
        Returns:
            dict: Prediction results (average across frames)
        """
        start_time = time.time()
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video has no frames: {video_path}")

        if target_fps <= 0:
            cap.release()
            raise ValueError("target_fps must be >= 1")

        step = 1 if fps <= 0 else max(1, int(fps / target_fps))

        all_fake_confidences = []
        all_real_confidences = []

        for frame_idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame_tensor = self.preprocess_image(frame)
            with torch.no_grad():
                outputs = self.model(frame_tensor)
                probabilities = F.softmax(outputs, dim=1)
                real_conf, fake_conf = probabilities[0].cpu().numpy()

            all_real_confidences.append(real_conf)
            all_fake_confidences.append(fake_conf)
        
        cap.release()

        if len(all_fake_confidences) == 0:
            raise ValueError(f"No frames could be decoded from video: {video_path}")
        
        # Average confidences across frames
        avg_real_conf = float(np.mean(all_real_confidences))
        avg_fake_conf = float(np.mean(all_fake_confidences))
        
        processing_time = time.time() - start_time
        
        return {
            'is_deepfake': avg_fake_conf > avg_real_conf,
            'confidence': float(np.max([avg_real_conf, avg_fake_conf])),
            'real_confidence': avg_real_conf,
            'fake_confidence': avg_fake_conf,
            'processing_time': processing_time,
            'num_frames': len(all_fake_confidences)
        }


# Initialize inference engine
inference = DeepfakeInference(MODEL_PATH, DEVICE)


# Cleanup scheduler (optional)
scheduler = BackgroundScheduler() if BackgroundScheduler is not None else None


def cleanup_old_files():
    """
    Delete files older than CLEANUP_INTERVAL_MINUTES.
    """
    try:
        files_to_delete = db.get_files_to_delete(minutes=CLEANUP_INTERVAL_MINUTES)
        
        deleted_count = 0
        for file_path in files_to_delete:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    deleted_count += 1
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")
        
        # Mark as deleted in database
        db.cleanup_old_files(minutes=CLEANUP_INTERVAL_MINUTES)
        
        print(f"Cleanup job: Deleted {deleted_count} files at {datetime.now()}")
    except Exception as e:
        print(f"Error in cleanup_old_files: {e}")


# Schedule cleanup job (if scheduler is available)
if scheduler is not None:
    scheduler.add_job(cleanup_old_files, 'interval', minutes=CLEANUP_INTERVAL_MINUTES)


# API Endpoints

@app.on_event("startup")
async def startup_event():
    """Start background scheduler."""
    if scheduler is None:
        print("Cleanup scheduler disabled (apscheduler not installed)")
        return
    scheduler.start()
    print("Cleanup scheduler started")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown background scheduler."""
    if scheduler is None:
        return
    scheduler.shutdown()
    print("Cleanup scheduler stopped")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/detect-image")
async def detect_image(file: UploadFile = File(...)):
    """
    Detect deepfake in uploaded image.
    
    Args:
        file: Image file (JPG, PNG)
        
    Returns:
        Detection result with confidence scores
    """
    try:
        # Validate file
        if file.content_type not in ['image/jpeg', 'image/png']:
            raise HTTPException(status_code=400, detail="Invalid file type. Only JPG and PNG supported.")
        
        # Save uploaded file
        file_path = os.path.join(UPLOADS_DIR, file.filename)
        with open(file_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        # Log upload
        file_size_mb = len(content) / (1024 * 1024)
        db.log_upload(file.filename, file_path, 'image', file_size_mb)
        
        # Run inference
        result = inference.predict_image(file_path)
        
        # Save to database
        detection_id = db.save_detection(
            file_name=file.filename,
            file_type='image',
            file_path=file_path,
            is_deepfake=result['is_deepfake'],
            confidence=result['confidence'],
            real_confidence=result['real_confidence'],
            fake_confidence=result['fake_confidence'],
            processing_time=result['processing_time'],
            num_frames=result['num_frames']
        )
        
        # Save metadata
        db.save_file_metadata(
            detection_id=detection_id,
            file_size_mb=file_size_mb
        )
        
        return DetectionResult(
            file_name=file.filename,
            file_type='image',
            is_deepfake=result['is_deepfake'],
            confidence=result['confidence'],
            real_confidence=result['real_confidence'],
            fake_confidence=result['fake_confidence'],
            processing_time=result['processing_time'],
            num_frames_analyzed=result['num_frames']
        )
    
    except Exception as e:
        print(f"Error in detect_image: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect-video")
async def detect_video(file: UploadFile = File(...)):
    """
    Detect deepfake in uploaded video.
    
    Args:
        file: Video file (.mp4, .avi)
        
    Returns:
        Detection result with averaged confidence across frames
    """
    try:
        # Validate file
        if file.content_type not in ['video/mp4', 'video/quicktime', 'video/x-msvideo']:
            raise HTTPException(status_code=400, detail="Invalid file type. Only MP4, MOV, AVI supported.")
        
        # Save uploaded file
        file_path = os.path.join(UPLOADS_DIR, file.filename)
        with open(file_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        # Log upload
        file_size_mb = len(content) / (1024 * 1024)
        db.log_upload(file.filename, file_path, 'video', file_size_mb)
        
        # Run inference (sample frames using the same FPS step logic as training)
        result = inference.predict_video(file_path, target_fps=1)
        
        # Save to database
        detection_id = db.save_detection(
            file_name=file.filename,
            file_type='video',
            file_path=file_path,
            is_deepfake=result['is_deepfake'],
            confidence=result['confidence'],
            real_confidence=result['real_confidence'],
            fake_confidence=result['fake_confidence'],
            processing_time=result['processing_time'],
            num_frames=result['num_frames']
        )
        
        # Save metadata
        db.save_file_metadata(
            detection_id=detection_id,
            file_size_mb=file_size_mb
        )
        
        return DetectionResult(
            file_name=file.filename,
            file_type='video',
            is_deepfake=result['is_deepfake'],
            confidence=result['confidence'],
            real_confidence=result['real_confidence'],
            fake_confidence=result['fake_confidence'],
            processing_time=result['processing_time'],
            num_frames_analyzed=result['num_frames']
        )
    
    except Exception as e:
        print(f"Error in detect_video: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_history(limit: int = 50):
    """
    Get detection history.
    
    Args:
        limit: Maximum number of records (default: 50)
        
    Returns:
        List of detection records
    """
    try:
        detections = db.get_detection_history(limit=limit)
        return DetectionHistory(detections=detections)
    except Exception as e:
        print(f"Error in get_history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """
    Get database statistics.
    
    Returns:
        Stats about detections and files
    """
    try:
        stats = db.get_stats()
        return DatabaseStats(**stats)
    except Exception as e:
        print(f"Error in get_stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/detection/{detection_id}")
async def get_detection(detection_id: int):
    """
    Get specific detection record.
    
    Args:
        detection_id: ID of detection record
        
    Returns:
        Detection record with metadata
    """
    try:
        detection = db.get_detection_by_id(detection_id)
        if not detection:
            raise HTTPException(status_code=404, detail="Detection not found")
        return detection
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in get_detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(
        app,
        host='0.0.0.0',
        port=8000,
        reload=False
    )
