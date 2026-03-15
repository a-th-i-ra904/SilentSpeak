#! /usr/bin/env python
# -*- coding: utf-8 -*-
import warnings
import torchvision
import os
import cv2
import numpy as np

# Fix for mediapipe >= 0.10.x
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Fallback to legacy API if available
try:
    _face_detection = mp.solutions.face_detection
    LEGACY_MP = True
except AttributeError:
    LEGACY_MP = False

class LandmarksDetector:
    def __init__(self):
        if LEGACY_MP:
            self.mp_face_detection = mp.solutions.face_detection
            self.short_range_detector = self.mp_face_detection.FaceDetection(
                min_detection_confidence=0.5, model_selection=0)
            self.full_range_detector = self.mp_face_detection.FaceDetection(
                min_detection_confidence=0.5, model_selection=1)
        else:
            # Use new MediaPipe Tasks API
            base_opts_short = mp_python.BaseOptions(
                model_asset_path=self._get_model_path())
            base_opts_full  = mp_python.BaseOptions(
                model_asset_path=self._get_model_path())
            opts_short = mp_vision.FaceDetectorOptions(
                base_options=base_opts_short, min_detection_confidence=0.5)
            opts_full  = mp_vision.FaceDetectorOptions(
                base_options=base_opts_full,  min_detection_confidence=0.5)
            self.short_range_detector = mp_vision.FaceDetector.create_from_options(opts_short)
            self.full_range_detector  = mp_vision.FaceDetector.create_from_options(opts_full)

    def _get_model_path(self):
        import urllib.request, tempfile
        path = os.path.join(tempfile.gettempdir(), "blaze_face_short_range.tflite")
        if not os.path.exists(path):
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
                path)
        return path

    def __call__(self, filename):
        video_frames = torchvision.io.read_video(filename, pts_unit='sec')[0].numpy()
        landmarks = self.detect(video_frames, self.full_range_detector)
        if all(element is None for element in landmarks):
            landmarks = self.detect(video_frames, self.short_range_detector)
            assert any(l is not None for l in landmarks), "Cannot detect any frames in the video"
        return landmarks

    def detect(self, video_frames, detector):
        landmarks = []
        for frame in video_frames:
            if LEGACY_MP:
                results = detector.process(frame)
                if not results.detections:
                    landmarks.append(None)
                    continue
                detections = results.detections
            else:
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=frame)
                result    = detector.detect(mp_image)
                if not result.detections:
                    landmarks.append(None)
                    continue
                detections = result.detections

            face_points = []
            max_id, max_size = 0, 0
            ih, iw = frame.shape[:2]

            for idx, det in enumerate(detections):
                if LEGACY_MP:
                    bb   = det.location_data.relative_bounding_box
                    bbox = (int(bb.xmin*iw), int(bb.ymin*ih),
                            int(bb.width*iw), int(bb.height*ih))
                    bbox_size = bbox[2] + bbox[3]
                    if bbox_size > max_size:
                        max_id, max_size = idx, bbox_size
                    kp = det.location_data.relative_keypoints
                    lmx = [[int(kp[i].x*iw), int(kp[i].y*ih)] for i in range(4)]
                else:
                    bb   = det.bounding_box
                    bbox_size = bb.width + bb.height
                    if bbox_size > max_size:
                        max_id, max_size = idx, bbox_size
                    kp  = det.keypoints
                    lmx = [[int(k.x*iw), int(k.y*ih)] for k in kp[:4]]
                face_points.append(lmx)

            if face_points:
                landmarks.append(np.array(face_points[max_id]))
            else:
                landmarks.append(None)
        return landmarks
