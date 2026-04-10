from pathlib import Path

from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render

from .forms import UploadFileForm
from .models import PredictionRecord
from .services.preprocessing import detect_and_crop_face, get_face_detector, preprocess_bgr_image, read_image
from .services.report_service import build_text_report
from .services.video_service import predict_video
from .services.model_service import get_predictor


def home(request):
    return render(request, "detector/home.html")


def upload_file(request):
    form = UploadFileForm()
    return render(request, "detector/upload.html", {"form": form})


def detect_file(request):
    if request.method != "POST":
        return redirect("upload")

    form = UploadFileForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.error(request, "Please upload a valid image/video file.")
        return redirect("upload")

    record = form.save(commit=False)
    upload = request.FILES["uploaded_file"]
    record.filename = upload.name
    suffix = Path(upload.name).suffix.lower()
    is_video = suffix in [".mp4", ".avi", ".mov", ".mkv"]
    record.file_type = "video" if is_video else "image"
    record.save()

    try:
        if is_video:
            label, confidence = predict_video(record.uploaded_file.path)
        else:
            frame = read_image(record.uploaded_file.path)
            if frame is None:
                messages.error(request, "Could not process uploaded image.")
                record.delete()
                return redirect("upload")
            face = detect_and_crop_face(frame, get_face_detector())
            tensor = preprocess_bgr_image(face)
            label, confidence = get_predictor().predict_tensor(tensor)
    except FileNotFoundError:
        messages.error(request, "No trained model found. Train and place `deepfake_model.pth` in project root.")
        record.delete()
        return redirect("upload")
    except Exception:
        messages.error(request, "Prediction failed due to model/runtime error. Please retry.")
        record.delete()
        return redirect("upload")

    record.prediction_result = label
    record.confidence_score = confidence
    record.save(update_fields=["prediction_result", "confidence_score"])

    request.session["last_record_id"] = record.id
    return redirect("result")


def result_view(request):
    record_id = request.session.get("last_record_id")
    if not record_id:
        messages.info(request, "No detection result available yet.")
        return redirect("upload")
    record = get_object_or_404(PredictionRecord, id=record_id)
    return render(request, "detector/result.html", {"record": record})


def history_view(request):
    records = PredictionRecord.objects.all()
    return render(request, "detector/history.html", {"records": records})


def download_report(request, record_id: int):
    record = get_object_or_404(PredictionRecord, id=record_id)
    return build_text_report(record)
