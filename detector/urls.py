from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("upload/", views.upload_file, name="upload"),
    path("detect/", views.detect_file, name="detect"),
    path("result/", views.result_view, name="result"),
    path("history/", views.history_view, name="history"),
    path("history/<int:record_id>/report/", views.download_report, name="download_report"),
]
