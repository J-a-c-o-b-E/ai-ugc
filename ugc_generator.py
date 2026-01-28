#!/usr/bin/env python3
"""
AI UGC Video Generator
Automatically creates AI character UGC videos from TikTok source videos.

Flow:
1. Download TikTok video
2. Detect UGC segments (where person appears)
3. Extract frames and cut clips
4. Generate AI character images via Gemini
5. Create motion videos via Kling AI
"""

import os
import sys
import json
import time
import shutil
import hashlib
import logging
import tempfile
import subprocess
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import re

import cv2
import numpy as np
import requests

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Character:
    """AI Character profile for consistent generation"""
    name: str
    description: str
    
    def to_prompt(self) -> str:
        return self.description


@dataclass 
class UGCSegment:
    """A detected UGC segment from the source video"""
    index: int
    start_time: float
    end_time: float
    clip_path: Optional[str] = None
    frame_path: Optional[str] = None
    ai_frame_path: Optional[str] = None
    output_video_path: Optional[str] = None
    
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class ProcessingJob:
    """Full processing job state"""
    tiktok_url: str
    character: Character
    source_video_path: Optional[str] = None
    segments: list = field(default_factory=list)
    output_videos: list = field(default_factory=list)
    status: str = "pending"
    error: Optional[str] = None


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Application configuration"""
    # Directories
    BASE_DIR = Path("/home/claude/ugc-generator")
    TEMP_DIR = BASE_DIR / "temp"
    OUTPUT_DIR = BASE_DIR / "output"
    CHARACTERS_DIR = BASE_DIR / "characters"
    
    # API Keys (set via environment or .env file)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    KLING_API_KEY = os.getenv("KLING_API_KEY", "")
    KLING_API_SECRET = os.getenv("KLING_API_SECRET", "")
    
    # Processing settings
    MIN_SEGMENT_DURATION = 3.0  # Kling minimum
    FACE_DETECTION_CONFIDENCE = 0.5
    SCENE_THRESHOLD = 30.0
    
    # Kling settings
    KLING_BASE_URL = "https://api.klingai.com"
    KLING_VIDEO_DURATION = 5  # seconds
    
    @classmethod
    def ensure_dirs(cls):
        """Create necessary directories"""
        for d in [cls.TEMP_DIR, cls.OUTPUT_DIR, cls.CHARACTERS_DIR]:
            d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# TIKTOK DOWNLOADER
# =============================================================================

class TikTokDownloader:
    """Download TikTok videos using yt-dlp"""
    
    @staticmethod
    def download(url: str, output_dir: Path) -> str:
        """Download TikTok video and return path"""
        logger.info(f"Downloading TikTok video: {url}")
        
        # Generate unique filename
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        output_template = str(output_dir / f"tiktok_{url_hash}.%(ext)s")
        
        cmd = [
            "yt-dlp",
            "--no-warnings",
            "-f", "best[ext=mp4]/best",
            "-o", output_template,
            "--no-playlist",
            url
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                raise Exception(f"yt-dlp failed: {result.stderr}")
            
            # Find downloaded file
            for f in output_dir.glob(f"tiktok_{url_hash}.*"):
                logger.info(f"Downloaded: {f}")
                return str(f)
                
            raise Exception("Download completed but file not found")
            
        except subprocess.TimeoutExpired:
            raise Exception("Download timed out after 120 seconds")


# =============================================================================
# UGC SEGMENT DETECTOR
# =============================================================================

class UGCDetector:
    """Detect UGC segments in video using face detection and scene analysis"""
    
    def __init__(self):
        # Load face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # Also try profile faces
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )
    
    def detect_faces(self, frame: np.ndarray) -> bool:
        """Check if frame contains a face"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Try frontal face detection
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )
        if len(faces) > 0:
            return True
            
        # Try profile face detection
        profiles = self.profile_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )
        return len(profiles) > 0
    
    def detect_scene_changes(self, video_path: str, threshold: float = 30.0) -> list:
        """Detect scene changes in video"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        scene_changes = [0.0]  # Start with beginning
        prev_frame = None
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale and resize for faster processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90))
            
            if prev_frame is not None:
                # Calculate frame difference
                diff = cv2.absdiff(prev_frame, gray)
                mean_diff = np.mean(diff)
                
                if mean_diff > threshold:
                    timestamp = frame_idx / fps
                    # Avoid duplicate detections
                    if timestamp - scene_changes[-1] > 0.5:
                        scene_changes.append(timestamp)
            
            prev_frame = gray
            frame_idx += 1
        
        cap.release()
        
        # Add end timestamp
        total_duration = frame_idx / fps
        scene_changes.append(total_duration)
        
        return scene_changes
    
    def detect_ugc_segments(self, video_path: str) -> list[UGCSegment]:
        """
        Detect UGC segments where a person appears.
        Returns list of UGCSegment objects.
        """
        logger.info(f"Detecting UGC segments in: {video_path}")
        
        # Get scene changes
        scene_times = self.detect_scene_changes(video_path)
        logger.info(f"Found {len(scene_times)-1} potential scenes")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        segments = []
        segment_idx = 0
        
        # Analyze each scene
        for i in range(len(scene_times) - 1):
            start_time = scene_times[i]
            end_time = scene_times[i + 1]
            
            # Sample frames from this scene
            start_frame = int(start_time * fps)
            end_frame = min(int(end_time * fps), total_frames - 1)
            
            # Sample 3 frames from the scene
            sample_frames = [
                start_frame,
                (start_frame + end_frame) // 2,
                end_frame - 1
            ]
            
            face_detected = False
            for frame_num in sample_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if ret and self.detect_faces(frame):
                    face_detected = True
                    break
            
            if face_detected:
                segments.append(UGCSegment(
                    index=segment_idx,
                    start_time=start_time,
                    end_time=end_time
                ))
                segment_idx += 1
                logger.info(f"UGC segment found: {start_time:.2f}s - {end_time:.2f}s")
        
        cap.release()
        
        # Merge adjacent segments if they're very close
        merged = self._merge_adjacent_segments(segments)
        logger.info(f"Found {len(merged)} UGC segments after merging")
        
        return merged
    
    def _merge_adjacent_segments(self, segments: list, gap_threshold: float = 0.3) -> list:
        """Merge segments that are very close together"""
        if not segments:
            return []
        
        merged = [segments[0]]
        for seg in segments[1:]:
            last = merged[-1]
            if seg.start_time - last.end_time < gap_threshold:
                # Merge with previous
                merged[-1] = UGCSegment(
                    index=last.index,
                    start_time=last.start_time,
                    end_time=seg.end_time
                )
            else:
                seg.index = len(merged)
                merged.append(seg)
        
        return merged


# =============================================================================
# VIDEO PROCESSOR
# =============================================================================

class VideoProcessor:
    """Handle video cutting, frame extraction, and looping"""
    
    @staticmethod
    def cut_clip(video_path: str, start: float, end: float, output_path: str) -> str:
        """Cut a clip from video"""
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", video_path,
            "-t", str(end - start),
            "-c:v", "libx264",
            "-c:a", "aac",
            "-preset", "fast",
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
    
    @staticmethod
    def extract_first_frame(video_path: str, output_path: str) -> str:
        """Extract first frame from video"""
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vframes", "1",
            "-q:v", "2",
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
    
    @staticmethod
    def loop_video_to_duration(video_path: str, min_duration: float, output_path: str) -> str:
        """Loop video to meet minimum duration requirement"""
        # Get current duration
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ]
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        current_duration = float(result.stdout.strip())
        
        if current_duration >= min_duration:
            shutil.copy(video_path, output_path)
            return output_path
        
        # Calculate loops needed
        loops_needed = int(np.ceil(min_duration / current_duration))
        
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", str(loops_needed - 1),
            "-i", video_path,
            "-t", str(min_duration + 0.5),  # Slight buffer
            "-c:v", "libx264",
            "-c:a", "aac",
            "-preset", "fast",
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        logger.info(f"Looped video from {current_duration:.2f}s to {min_duration}s+")
        return output_path
    
    @staticmethod
    def crop_watermark(image_path: str, output_path: str, crop_pixels: int = 50) -> str:
        """Crop bottom of image to remove watermark"""
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        cropped = img[:h-crop_pixels, :, :]
        cv2.imwrite(output_path, cropped)
        return output_path


# =============================================================================
# GEMINI IMAGE GENERATOR
# =============================================================================

class GeminiImageGenerator:
    """Generate AI character images using Gemini"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        
    def generate_character_image(
        self, 
        reference_image_path: str, 
        character: Character,
        output_path: str
    ) -> str:
        """
        Generate AI character image based on reference frame and character description.
        Uses Gemini's image generation capabilities.
        """
        logger.info(f"Generating AI character image for segment")
        
        # Read reference image
        with open(reference_image_path, "rb") as f:
            image_data = f.read()
        
        import base64
        image_b64 = base64.b64encode(image_data).decode()
        
        # Construct prompt
        prompt = f"""Remove the text and make her look like this - just replace the person in the picture I give you, nothing else:

{character.to_prompt()}

Keep the same pose, composition, and background. Only change the person to match this description."""

        # Call Gemini API
        url = f"{self.base_url}/models/gemini-2.0-flash-exp:generateContent?key={self.api_key}"
        
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_b64
                        }
                    }
                ]
            }],
            "generationConfig": {
                "responseModalities": ["image", "text"],
                "responseMimeType": "image/jpeg"
            }
        }
        
        response = requests.post(url, json=payload, timeout=120)
        
        if response.status_code != 200:
            raise Exception(f"Gemini API error: {response.status_code} - {response.text}")
        
        result = response.json()
        
        # Extract generated image from response
        try:
            candidates = result.get("candidates", [])
            if not candidates:
                raise Exception("No candidates in Gemini response")
            
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                if "inlineData" in part:
                    img_data = base64.b64decode(part["inlineData"]["data"])
                    with open(output_path, "wb") as f:
                        f.write(img_data)
                    logger.info(f"Generated AI character image: {output_path}")
                    return output_path
            
            raise Exception("No image in Gemini response")
            
        except Exception as e:
            logger.error(f"Failed to parse Gemini response: {e}")
            raise


# =============================================================================
# KLING AI VIDEO GENERATOR
# =============================================================================

class KlingVideoGenerator:
    """Generate motion videos using Kling AI"""
    
    def __init__(self, api_key: str, api_secret: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = "https://api.klingai.com/v1"
        self._token = None
        self._token_expires = 0
    
    def _get_token(self) -> str:
        """Get or refresh JWT token"""
        import jwt
        
        current_time = time.time()
        if self._token and current_time < self._token_expires - 60:
            return self._token
        
        # Generate JWT
        headers = {
            "alg": "HS256",
            "typ": "JWT"
        }
        payload = {
            "iss": self.api_key,
            "exp": int(current_time) + 1800,  # 30 min
            "nbf": int(current_time) - 5
        }
        
        self._token = jwt.encode(payload, self.api_secret, algorithm="HS256", headers=headers)
        self._token_expires = payload["exp"]
        
        return self._token
    
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._get_token()}",
            "Content-Type": "application/json"
        }
    
    def create_motion_video(
        self,
        image_path: str,
        reference_video_path: str,
        output_path: str,
        duration: int = 5
    ) -> str:
        """
        Create motion video using Kling's image-to-video with motion reference.
        """
        logger.info("Creating Kling motion video...")
        
        import base64
        
        # Read and encode image
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode()
        
        # Read and encode reference video
        with open(reference_video_path, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode()
        
        # Create task
        url = f"{self.base_url}/videos/image2video"
        
        payload = {
            "model_name": "kling-v1-5",
            "image": image_b64,
            "mode": "std",
            "duration": str(duration),
            "cfg_scale": 0.5,
            "dynamic_masks": [{
                "mask_type": "reference_video",
                "reference_video": video_b64,
                "trajectories": []
            }]
        }
        
        response = requests.post(url, json=payload, headers=self._headers(), timeout=60)
        
        if response.status_code != 200:
            raise Exception(f"Kling API error: {response.status_code} - {response.text}")
        
        result = response.json()
        task_id = result.get("data", {}).get("task_id")
        
        if not task_id:
            raise Exception(f"No task_id in Kling response: {result}")
        
        logger.info(f"Kling task created: {task_id}")
        
        # Poll for completion
        return self._wait_for_video(task_id, output_path)
    
    def _wait_for_video(self, task_id: str, output_path: str, max_wait: int = 600) -> str:
        """Poll for video completion and download"""
        url = f"{self.base_url}/videos/image2video/{task_id}"
        
        start_time = time.time()
        while time.time() - start_time < max_wait:
            response = requests.get(url, headers=self._headers(), timeout=30)
            
            if response.status_code != 200:
                raise Exception(f"Kling status error: {response.status_code}")
            
            result = response.json()
            status = result.get("data", {}).get("task_status")
            
            if status == "succeed":
                # Get video URL
                videos = result.get("data", {}).get("task_result", {}).get("videos", [])
                if videos:
                    video_url = videos[0].get("url")
                    # Download video
                    video_response = requests.get(video_url, timeout=120)
                    with open(output_path, "wb") as f:
                        f.write(video_response.content)
                    logger.info(f"Kling video saved: {output_path}")
                    return output_path
                raise Exception("No video URL in completed task")
            
            elif status == "failed":
                error = result.get("data", {}).get("task_status_msg", "Unknown error")
                raise Exception(f"Kling task failed: {error}")
            
            logger.info(f"Kling task status: {status}, waiting...")
            time.sleep(10)
        
        raise Exception(f"Kling task timed out after {max_wait}s")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

class UGCGenerator:
    """Main pipeline orchestrator"""
    
    def __init__(self, gemini_key: str = None, kling_key: str = None, kling_secret: str = None):
        Config.ensure_dirs()
        
        self.downloader = TikTokDownloader()
        self.detector = UGCDetector()
        self.processor = VideoProcessor()
        
        # Initialize APIs if keys provided
        self.gemini = None
        self.kling = None
        
        if gemini_key:
            self.gemini = GeminiImageGenerator(gemini_key)
        
        if kling_key and kling_secret:
            self.kling = KlingVideoGenerator(kling_key, kling_secret)
    
    def process(self, tiktok_url: str, character: Character) -> ProcessingJob:
        """
        Full processing pipeline:
        1. Download TikTok
        2. Detect UGC segments
        3. Cut clips and extract frames
        4. Generate AI character images
        5. Create motion videos
        """
        job = ProcessingJob(tiktok_url=tiktok_url, character=character)
        
        try:
            # Create job-specific temp directory
            job_id = hashlib.md5(f"{tiktok_url}{time.time()}".encode()).hexdigest()[:8]
            job_dir = Config.TEMP_DIR / job_id
            job_dir.mkdir(exist_ok=True)
            
            # Step 1: Download
            job.status = "downloading"
            logger.info("=" * 50)
            logger.info("STEP 1: Downloading TikTok video")
            job.source_video_path = self.downloader.download(tiktok_url, job_dir)
            
            # Step 2: Detect segments
            job.status = "detecting"
            logger.info("=" * 50)
            logger.info("STEP 2: Detecting UGC segments")
            job.segments = self.detector.detect_ugc_segments(job.source_video_path)
            
            if not job.segments:
                raise Exception("No UGC segments detected in video")
            
            # Step 3: Process each segment
            job.status = "processing"
            for i, segment in enumerate(job.segments):
                logger.info("=" * 50)
                logger.info(f"STEP 3.{i+1}: Processing segment {segment.index}")
                
                # Cut clip
                clip_path = str(job_dir / f"clip_{segment.index}.mp4")
                self.processor.cut_clip(
                    job.source_video_path,
                    segment.start_time,
                    segment.end_time,
                    clip_path
                )
                segment.clip_path = clip_path
                
                # Loop if too short
                if segment.duration < Config.MIN_SEGMENT_DURATION:
                    looped_path = str(job_dir / f"clip_{segment.index}_looped.mp4")
                    self.processor.loop_video_to_duration(
                        clip_path,
                        Config.MIN_SEGMENT_DURATION,
                        looped_path
                    )
                    segment.clip_path = looped_path
                
                # Extract first frame
                frame_path = str(job_dir / f"frame_{segment.index}.jpg")
                self.processor.extract_first_frame(segment.clip_path, frame_path)
                segment.frame_path = frame_path
                
                # Step 4: Generate AI character image
                if self.gemini:
                    logger.info(f"STEP 4.{i+1}: Generating AI character image")
                    ai_frame_path = str(job_dir / f"ai_frame_{segment.index}.jpg")
                    
                    try:
                        self.gemini.generate_character_image(
                            segment.frame_path,
                            character,
                            ai_frame_path
                        )
                        
                        # Crop watermark
                        clean_path = str(job_dir / f"ai_frame_{segment.index}_clean.jpg")
                        self.processor.crop_watermark(ai_frame_path, clean_path)
                        segment.ai_frame_path = clean_path
                        
                    except Exception as e:
                        logger.error(f"Gemini generation failed: {e}")
                        segment.ai_frame_path = segment.frame_path  # Fallback
                
                # Step 5: Create motion video via Kling
                if self.kling and segment.ai_frame_path:
                    logger.info(f"STEP 5.{i+1}: Creating Kling motion video")
                    output_path = str(Config.OUTPUT_DIR / f"ugc_{job_id}_{segment.index}.mp4")
                    
                    try:
                        self.kling.create_motion_video(
                            segment.ai_frame_path,
                            segment.clip_path,
                            output_path
                        )
                        segment.output_video_path = output_path
                        job.output_videos.append(output_path)
                        
                    except Exception as e:
                        logger.error(f"Kling video creation failed: {e}")
            
            job.status = "completed"
            logger.info("=" * 50)
            logger.info(f"COMPLETED! Generated {len(job.output_videos)} videos")
            
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            logger.error(f"Pipeline failed: {e}")
        
        return job


# =============================================================================
# CHARACTER MANAGEMENT
# =============================================================================

def save_character(character: Character):
    """Save character to JSON file"""
    path = Config.CHARACTERS_DIR / f"{character.name.lower().replace(' ', '_')}.json"
    with open(path, "w") as f:
        json.dump(asdict(character), f, indent=2)
    logger.info(f"Character saved: {path}")


def load_character(name: str) -> Character:
    """Load character from JSON file"""
    path = Config.CHARACTERS_DIR / f"{name.lower().replace(' ', '_')}.json"
    if not path.exists():
        raise FileNotFoundError(f"Character not found: {name}")
    with open(path) as f:
        data = json.load(f)
    return Character(**data)


def list_characters() -> list[str]:
    """List all saved characters"""
    Config.ensure_dirs()
    return [f.stem for f in Config.CHARACTERS_DIR.glob("*.json")]


# =============================================================================
# CLI
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="AI UGC Video Generator")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Process command
    process_parser = subparsers.add_parser("process", help="Process a TikTok video")
    process_parser.add_argument("url", help="TikTok video URL")
    process_parser.add_argument("--character", "-c", required=True, help="Character name")
    process_parser.add_argument("--gemini-key", help="Gemini API key (or set GEMINI_API_KEY)")
    process_parser.add_argument("--kling-key", help="Kling API key (or set KLING_API_KEY)")
    process_parser.add_argument("--kling-secret", help="Kling API secret (or set KLING_API_SECRET)")
    
    # Character commands
    char_parser = subparsers.add_parser("character", help="Manage characters")
    char_subparsers = char_parser.add_subparsers(dest="char_command")
    
    create_parser = char_subparsers.add_parser("create", help="Create a character")
    create_parser.add_argument("name", help="Character name")
    create_parser.add_argument("--description", "-d", required=True, help="Character description")
    
    list_parser = char_subparsers.add_parser("list", help="List characters")
    
    show_parser = char_subparsers.add_parser("show", help="Show character details")
    show_parser.add_argument("name", help="Character name")
    
    # Detect command (for testing)
    detect_parser = subparsers.add_parser("detect", help="Detect UGC segments only")
    detect_parser.add_argument("url", help="TikTok video URL")
    
    args = parser.parse_args()
    
    if args.command == "process":
        # Load character
        try:
            character = load_character(args.character)
        except FileNotFoundError:
            print(f"Character '{args.character}' not found. Create it first with:")
            print(f"  python ugc_generator.py character create {args.character} --description '...'")
            sys.exit(1)
        
        # Get API keys
        gemini_key = args.gemini_key or Config.GEMINI_API_KEY
        kling_key = args.kling_key or Config.KLING_API_KEY
        kling_secret = args.kling_secret or Config.KLING_API_SECRET
        
        if not gemini_key:
            print("Warning: No Gemini API key provided. AI character generation will be skipped.")
        if not kling_key or not kling_secret:
            print("Warning: No Kling API keys provided. Motion video generation will be skipped.")
        
        # Run pipeline
        generator = UGCGenerator(gemini_key, kling_key, kling_secret)
        job = generator.process(args.url, character)
        
        print("\n" + "=" * 50)
        print(f"Job Status: {job.status}")
        print(f"Segments Found: {len(job.segments)}")
        print(f"Videos Generated: {len(job.output_videos)}")
        
        if job.output_videos:
            print("\nOutput Videos:")
            for v in job.output_videos:
                print(f"  - {v}")
        
        if job.error:
            print(f"\nError: {job.error}")
    
    elif args.command == "character":
        if args.char_command == "create":
            character = Character(name=args.name, description=args.description)
            save_character(character)
            print(f"Character '{args.name}' created!")
        
        elif args.char_command == "list":
            chars = list_characters()
            if chars:
                print("Saved characters:")
                for c in chars:
                    print(f"  - {c}")
            else:
                print("No characters saved yet.")
        
        elif args.char_command == "show":
            try:
                char = load_character(args.name)
                print(f"Name: {char.name}")
                print(f"Description:\n{char.description}")
            except FileNotFoundError:
                print(f"Character '{args.name}' not found.")
    
    elif args.command == "detect":
        # Just download and detect
        Config.ensure_dirs()
        downloader = TikTokDownloader()
        detector = UGCDetector()
        
        video_path = downloader.download(args.url, Config.TEMP_DIR)
        segments = detector.detect_ugc_segments(video_path)
        
        print(f"\nFound {len(segments)} UGC segments:")
        for seg in segments:
            print(f"  Segment {seg.index}: {seg.start_time:.2f}s - {seg.end_time:.2f}s ({seg.duration:.2f}s)")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
