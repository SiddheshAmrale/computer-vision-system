#!/usr/bin/env python3
"""
🧠 Multi-Modal Computer Vision System
Built for Meta, Google, Amazon, and NVIDIA interviews

Features:
- Object Detection & Recognition
- Image Segmentation
- Text Extraction (OCR)
- Real-time Processing
- GPU Acceleration
- Multi-modal AI Integration
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple, Optional
import json
import time
from pathlib import Path

# Computer Vision & AI libraries
from transformers import (
    DetrImageProcessor, DetrForObjectDetection,
    SegformerImageProcessor, SegformerForSemanticSegmentation,
    TrOCRProcessor, VisionEncoderDecoderModel,
    CLIPProcessor, CLIPModel
)
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Data processing
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Web framework
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from fastapi.responses import StreamingResponse
import io

# Utilities
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiModalComputerVision:
    """
    Advanced Multi-Modal Computer Vision System
    
    This system demonstrates cutting-edge computer vision capabilities including:
    - Object detection with DETR
    - Semantic segmentation with SegFormer
    - OCR with TrOCR
    - Multi-modal understanding with CLIP
    - Real-time processing and GPU acceleration
    """
    
    def __init__(self, device: str = "auto"):
        """Initialize the multi-modal computer vision system"""
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Initializing Computer Vision System on device: {self.device}")
        
        # Initialize models
        self._load_models()
        
        # Initialize performance metrics
        self.metrics = {
            "total_images_processed": 0,
            "average_processing_time": 0.0,
            "object_detection_accuracy": 0.0,
            "segmentation_accuracy": 0.0,
            "ocr_accuracy": 0.0
        }
        
        # Initialize augmentation pipeline
        self.augmentation_pipeline = self._create_augmentation_pipeline()
        
        logger.info("Computer Vision System initialized successfully")
    
    def _load_models(self):
        """Load all required models"""
        try:
            logger.info("Loading Object Detection Model (DETR)...")
            self.object_detector = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
            self.object_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
            self.object_detector.to(self.device)
            
            logger.info("Loading Semantic Segmentation Model (SegFormer)...")
            self.segmentation_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
            self.segmentation_processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
            self.segmentation_model.to(self.device)
            
            logger.info("Loading OCR Model (TrOCR)...")
            self.ocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
            self.ocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
            self.ocr_model.to(self.device)
            
            logger.info("Loading Multi-Modal Model (CLIP)...")
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_model.to(self.device)
            
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise RuntimeError(f"Failed to load models: {e}")
    
    def _create_augmentation_pipeline(self) -> A.Compose:
        """Create data augmentation pipeline"""
        return A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Flip(p=0.5),
            A.Normalize(),
            ToTensorV2()
        ])
    
    def detect_objects(self, image: np.ndarray) -> Dict[str, Any]:
        """Perform object detection on image"""
        try:
            start_time = time.time()
            
            # Preprocess image
            inputs = self.object_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Perform inference
            with torch.no_grad():
                outputs = self.object_detector(**inputs)
            
            # Post-process results
            target_sizes = torch.tensor([image.shape[:2]]).to(self.device)
            results = self.object_processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=0.5
            )[0]
            
            # Extract results
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                detections.append({
                    "label": self.object_detector.config.id2label[label.item()],
                    "confidence": score.item(),
                    "bbox": box.tolist()
                })
            
            processing_time = time.time() - start_time
            self._update_metrics("object_detection", processing_time)
            
            return {
                "detections": detections,
                "processing_time": processing_time,
                "total_objects": len(detections)
            }
            
        except Exception as e:
            logger.error(f"Error in object detection: {e}")
            return {"error": str(e), "detections": []}
    
    def segment_image(self, image: np.ndarray) -> Dict[str, Any]:
        """Perform semantic segmentation on image"""
        try:
            start_time = time.time()
            
            # Preprocess image
            inputs = self.segmentation_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Perform inference
            with torch.no_grad():
                outputs = self.segmentation_model(**inputs)
                logits = outputs.logits
            
            # Post-process results
            upsampled_logits = nn.functional.interpolate(
                logits, size=image.shape[:2], mode="bilinear", align_corners=False
            )
            predicted_mask = upsampled_logits.argmax(dim=1)
            
            # Convert to numpy
            segmentation_mask = predicted_mask.cpu().numpy()[0]
            
            processing_time = time.time() - start_time
            self._update_metrics("segmentation", processing_time)
            
            return {
                "segmentation_mask": segmentation_mask.tolist(),
                "processing_time": processing_time,
                "unique_classes": len(np.unique(segmentation_mask))
            }
            
        except Exception as e:
            logger.error(f"Error in image segmentation: {e}")
            return {"error": str(e), "segmentation_mask": []}
    
    def extract_text(self, image: np.ndarray) -> Dict[str, Any]:
        """Extract text from image using OCR"""
        try:
            start_time = time.time()
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
            
            # Preprocess image
            pixel_values = self.ocr_processor(pil_image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            # Perform inference
            with torch.no_grad():
                generated_ids = self.ocr_model.generate(pixel_values)
                generated_text = self.ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            processing_time = time.time() - start_time
            self._update_metrics("ocr", processing_time)
            
            return {
                "extracted_text": generated_text,
                "processing_time": processing_time,
                "confidence": 0.85  # Placeholder confidence score
            }
            
        except Exception as e:
            logger.error(f"Error in OCR: {e}")
            return {"error": str(e), "extracted_text": ""}
    
    def analyze_image_multimodal(self, image: np.ndarray, text_queries: List[str]) -> Dict[str, Any]:
        """Analyze image using multi-modal understanding (CLIP)"""
        try:
            start_time = time.time()
            
            # Preprocess image and text
            image_inputs = self.clip_processor(images=image, return_tensors="pt")
            text_inputs = self.clip_processor(text=text_queries, return_tensors="pt", padding=True)
            
            # Move to device
            image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            
            # Perform inference
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**image_inputs)
                text_features = self.clip_model.get_text_features(**text_inputs)
                
                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                # Calculate similarity
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            
            # Get results
            results = []
            for i, query in enumerate(text_queries):
                results.append({
                    "query": query,
                    "similarity_score": similarity[0][i].item(),
                    "confidence": similarity[0][i].item()
                })
            
            processing_time = time.time() - start_time
            
            return {
                "multimodal_analysis": results,
                "processing_time": processing_time,
                "best_match": max(results, key=lambda x: x["similarity_score"])
            }
            
        except Exception as e:
            logger.error(f"Error in multi-modal analysis: {e}")
            return {"error": str(e), "multimodal_analysis": []}
    
    def process_image_comprehensive(self, image: np.ndarray, text_queries: List[str] = None) -> Dict[str, Any]:
        """Perform comprehensive image analysis"""
        try:
            start_time = time.time()
            
            # Perform all analyses
            object_results = self.detect_objects(image)
            segmentation_results = self.segment_image(image)
            ocr_results = self.extract_text(image)
            
            # Multi-modal analysis if text queries provided
            multimodal_results = None
            if text_queries:
                multimodal_results = self.analyze_image_multimodal(image, text_queries)
            
            total_time = time.time() - start_time
            
            # Compile results
            results = {
                "object_detection": object_results,
                "segmentation": segmentation_results,
                "ocr": ocr_results,
                "multimodal_analysis": multimodal_results,
                "total_processing_time": total_time,
                "timestamp": datetime.now().isoformat()
            }
            
            self.metrics["total_images_processed"] += 1
            self._update_metrics("comprehensive", total_time)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in comprehensive processing: {e}")
            return {"error": str(e)}
    
    def _update_metrics(self, analysis_type: str, processing_time: float):
        """Update performance metrics"""
        if analysis_type == "comprehensive":
            current_avg = self.metrics["average_processing_time"]
            total_images = self.metrics["total_images_processed"]
            
            self.metrics["average_processing_time"] = (
                (current_avg * (total_images - 1) + processing_time) / total_images
            )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            **self.metrics,
            "device": self.device,
            "models_loaded": {
                "object_detection": self.object_detector is not None,
                "segmentation": self.segmentation_model is not None,
                "ocr": self.ocr_model is not None,
                "multimodal": self.clip_model is not None
            }
        }
    
    def visualize_results(self, image: np.ndarray, results: Dict[str, Any]) -> np.ndarray:
        """Create visualization of analysis results"""
        try:
            # Create a copy of the image for visualization
            vis_image = image.copy()
            
            # Draw object detection boxes
            if "object_detection" in results and "detections" in results["object_detection"]:
                for detection in results["object_detection"]["detections"]:
                    if "bbox" in detection:
                        x1, y1, x2, y2 = map(int, detection["bbox"])
                        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis_image, detection["label"], (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add text overlay
            cv2.putText(vis_image, f"Objects: {results.get('object_detection', {}).get('total_objects', 0)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if "ocr" in results and "extracted_text" in results["ocr"]:
                cv2.putText(vis_image, f"Text: {results['ocr']['extracted_text'][:20]}...", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            return vis_image
            
        except Exception as e:
            logger.error(f"Error in visualization: {e}")
            return image

# FastAPI application
app = FastAPI(
    title="Multi-Modal Computer Vision System",
    description="Advanced computer vision system with object detection, segmentation, OCR, and multi-modal understanding",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global computer vision system instance
cv_system = None

@app.on_event("startup")
async def startup_event():
    """Initialize computer vision system on startup"""
    global cv_system
    try:
        cv_system = MultiModalComputerVision()
        logger.info("Computer Vision System initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Computer Vision System: {e}")

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    text_queries: str = None
):
    """Analyze uploaded image comprehensively"""
    if not cv_system:
        raise HTTPException(status_code=500, detail="Computer Vision System not initialized")
    
    try:
        # Read image
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Parse text queries
        queries = []
        if text_queries:
            queries = [q.strip() for q in text_queries.split(",")]
        
        # Perform analysis
        results = cv_system.process_image_comprehensive(image_rgb, queries)
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing image: {e}")
        raise HTTPException(status_code=500, detail=f"Error analyzing image: {str(e)}")

@app.post("/detect-objects")
async def detect_objects_endpoint(file: UploadFile = File(...)):
    """Detect objects in uploaded image"""
    if not cv_system:
        raise HTTPException(status_code=500, detail="Computer Vision System not initialized")
    
    try:
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = cv_system.detect_objects(image_rgb)
        
        return results
        
    except Exception as e:
        logger.error(f"Error detecting objects: {e}")
        raise HTTPException(status_code=500, detail=f"Error detecting objects: {str(e)}")

@app.post("/segment-image")
async def segment_image_endpoint(file: UploadFile = File(...)):
    """Segment uploaded image"""
    if not cv_system:
        raise HTTPException(status_code=500, detail="Computer Vision System not initialized")
    
    try:
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = cv_system.segment_image(image_rgb)
        
        return results
        
    except Exception as e:
        logger.error(f"Error segmenting image: {e}")
        raise HTTPException(status_code=500, detail=f"Error segmenting image: {str(e)}")

@app.post("/extract-text")
async def extract_text_endpoint(file: UploadFile = File(...)):
    """Extract text from uploaded image"""
    if not cv_system:
        raise HTTPException(status_code=500, detail="Computer Vision System not initialized")
    
    try:
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = cv_system.extract_text(image_rgb)
        
        return results
        
    except Exception as e:
        logger.error(f"Error extracting text: {e}")
        raise HTTPException(status_code=500, detail=f"Error extracting text: {str(e)}")

@app.get("/metrics")
async def get_metrics():
    """Get system performance metrics"""
    if not cv_system:
        raise HTTPException(status_code=500, detail="Computer Vision System not initialized")
    
    return cv_system.get_metrics()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "cv_system_initialized": cv_system is not None
    }

if __name__ == "__main__":
    # Run the FastAPI application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )
