document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const uploadForm = document.getElementById("uploadForm");
    const loading = document.getElementById("loading");
    const imagePreview = document.getElementById("imagePreview");
    const videoPreview = document.getElementById("videoPreview");
    const previewWrapper = document.getElementById("previewWrapper");

    if (!dropZone || !fileInput) return;

    const showPreview = (file) => {
        if (!file) return;
        const url = URL.createObjectURL(file);
        previewWrapper.classList.remove("d-none");
        imagePreview.classList.add("d-none");
        videoPreview.classList.add("d-none");
        if (file.type.startsWith("image")) {
            imagePreview.src = url;
            imagePreview.classList.remove("d-none");
        } else if (file.type.startsWith("video")) {
            videoPreview.src = url;
            videoPreview.classList.remove("d-none");
        }
    };

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            showPreview(e.dataTransfer.files[0]);
        }
    });
    fileInput.addEventListener("change", (e) => showPreview(e.target.files[0]));

    if (uploadForm) {
        uploadForm.addEventListener("submit", () => {
            loading?.classList.remove("d-none");
        });
    }
});
