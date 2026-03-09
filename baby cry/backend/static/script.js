document.addEventListener("DOMContentLoaded", function () {
    const fileInput = document.getElementById("audio-file");
    const fileName = document.getElementById("file-name");
    const analyzeBtn = document.getElementById("analyze-btn");
    const analysisResult = document.getElementById("analysis-result");

    fileInput.addEventListener("change", function (event) {
        const selectedFile = event.target.files[0];
        if (selectedFile && selectedFile.type.startsWith("audio/")) {
            fileName.textContent = `Selected file: ${selectedFile.name}`;
            analyzeBtn.disabled = false;
        } else {
            alert("Please select a valid audio file.");
            fileInput.value = "";
            fileName.textContent = "";
            analyzeBtn.disabled = true;
        }
    });

    analyzeBtn.addEventListener("click", function () {
        const file = fileInput.files[0];
        if (!file) {
            alert("Please select an audio file first.");
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        fetch("/upload", {
            method: "POST",
            body: formData
        })
            .then(response => response.json())
            .then(data => {
                analysisResult.textContent = data.analysis || "Analysis failed.";
            })
            .catch(error => {
                console.error("Error:", error);
                analysisResult.textContent = "An error occurred during analysis.";
            });
    });
});
