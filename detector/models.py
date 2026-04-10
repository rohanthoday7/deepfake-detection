from django.db import models


class PredictionRecord(models.Model):
    FILE_TYPE_CHOICES = (
        ("image", "Image"),
        ("video", "Video"),
    )
    RESULT_CHOICES = (
        ("REAL", "REAL"),
        ("DEEPFAKE", "DEEPFAKE"),
    )

    uploaded_file = models.FileField(upload_to="uploads/")
    filename = models.CharField(max_length=255)
    file_type = models.CharField(max_length=10, choices=FILE_TYPE_CHOICES)
    prediction_result = models.CharField(max_length=20, choices=RESULT_CHOICES)
    confidence_score = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.filename} - {self.prediction_result} ({self.confidence_score:.2f}%)"
