from django.contrib import admin

from .models import PredictionRecord


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = ("filename", "file_type", "prediction_result", "confidence_score", "created_at")
    list_filter = ("file_type", "prediction_result", "created_at")
    search_fields = ("filename",)
