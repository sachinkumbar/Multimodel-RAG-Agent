# video_processor.py
# ─────────────────────────────────────────────────────────────────────────────
# Processes extracted video files:
#   1. Keyframe extraction  — OpenCV  (local, lightweight)
#   2. Audio transcription  — Whisper (local, lightweight base model)
#
# Neither of these uses the HF Inference API — they run locally.
# ─────────────────────────────────────────────────────────────────────────────

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import whisper

from config import EXTRACTED_DIR, KEYFRAME_INTERVAL, WHISPER_MODEL


@dataclass
class VideoData:
    video_path:     str
    transcript:     str       = ""
    keyframe_paths: list[str] = field(default_factory=list)
    duration_sec:   float     = 0.0
    error:          Optional[str] = None


class VideoProcessor:
    """
    Extracts keyframes and transcribes audio from video files.
    Runs entirely locally — no API key required.

    Usage:
        processor = VideoProcessor()
        data      = processor.process("video.mp4")
    """

    def __init__(self):
        self.frames_dir = f"{EXTRACTED_DIR}/frames"
        os.makedirs(self.frames_dir, exist_ok=True)
        print(f"  🎙️   Loading Whisper '{WHISPER_MODEL}' model (local)...")
        self._whisper = whisper.load_model(WHISPER_MODEL)
        print(f"  ✅   Whisper ready")

    def process(self, video_path: str) -> VideoData:
        data = VideoData(video_path=video_path)
        print(f"\n  🎬  Processing: {os.path.basename(video_path)}")

        data.keyframe_paths = self._extract_keyframes(video_path)
        data.transcript     = self._transcribe(video_path)
        data.duration_sec   = self._get_duration(video_path)

        print(f"      Keyframes : {len(data.keyframe_paths)}")
        print(f"      Transcript: {len(data.transcript.split())} words")
        return data

    # ── PRIVATE ───────────────────────────────────────────────────────────────

    def _extract_keyframes(self, video_path: str) -> list[str]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        fps            = cap.get(cv2.CAP_PROP_FPS) or 24
        frame_interval = max(1, int(fps * KEYFRAME_INTERVAL))
        frame_count    = 0
        saved_count    = 0
        paths          = []
        base           = os.path.splitext(os.path.basename(video_path))[0]

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                path = f"{self.frames_dir}/{base}_f{saved_count:04d}.jpg"
                cv2.imwrite(path, frame)
                paths.append(path)
                saved_count += 1
            frame_count += 1

        cap.release()
        return paths

    def _transcribe(self, video_path: str) -> str:
        try:
            result = self._whisper.transcribe(video_path, fp16=False)
            return result.get("text", "").strip()
        except Exception as e:
            print(f"      ⚠️  Transcription failed: {e}")
            return ""

    def _get_duration(self, video_path: str) -> float:
        try:
            cap    = cv2.VideoCapture(video_path)
            fps    = cap.get(cv2.CAP_PROP_FPS) or 1
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            return frames / fps
        except Exception:
            return 0.0
