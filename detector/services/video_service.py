from collections import Counter
from typing import Tuple

from .model_service import predictor
from .preprocessing import detect_and_crop_face, extract_video_frames, get_face_detector, preprocess_bgr_image


def predict_video(video_path: str) -> Tuple[str, float]:
    detector = get_face_detector()
    frames = extract_video_frames(video_path, step=10)
    if not frames:
        return "REAL", 50.0

    labels = []
    confidences = []
    for frame in frames:
        face = detect_and_crop_face(frame, detector)
        tensor = preprocess_bgr_image(face)
        label, confidence = predictor.predict_tensor(tensor)
        labels.append(label)
        confidences.append(confidence)

    voted = Counter(labels).most_common(1)[0][0]
    voted_confidences = [c for l, c in zip(labels, confidences) if l == voted]
    final_confidence = sum(voted_confidences) / max(len(voted_confidences), 1)
    return voted, round(final_confidence, 2)
