// Camera functionality
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");
let isDrawing = false;

// Initialize camera
navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "environment" } })
  .then((stream) => {
    video.srcObject = stream;
  })
  .catch((err) => {
    console.error("Camera error:", err);
    document.getElementById("cameraTab").style.display = "none";
  });

// Drawing functionality
ctx.fillStyle = "black";
ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
ctx.strokeStyle = "white";
ctx.lineWidth = 20;
ctx.lineCap = "round";

drawCanvas.addEventListener("mousedown", startDrawing);
drawCanvas.addEventListener("mouseup", stopDrawing);
drawCanvas.addEventListener("mousemove", draw);
drawCanvas.addEventListener("touchstart", startDrawing);
drawCanvas.addEventListener("touchend", stopDrawing);
drawCanvas.addEventListener("touchmove", draw);

function startDrawing(e) {
  isDrawing = true;
  ctx.beginPath();
  const pos = getMousePos(e);
  ctx.moveTo(pos.x, pos.y);
}

function stopDrawing() {
  isDrawing = false;
}

function draw(e) {
  if (!isDrawing) return;
  const pos = getMousePos(e);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
  e.preventDefault();
}

function getMousePos(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: (e.clientX || e.touches[0].clientX) - rect.left,
    y: (e.clientY || e.touches[0].clientY) - rect.top,
  };
}

function clearCanvas() {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  document.getElementById("result").textContent = "";
}

// Prediction functionality
async function predictImage(imageSource) {
  try {
    showLoading(true);

    // Create temporary canvas for processing
    const tempCanvas = document.createElement("canvas");
    const tempCtx = tempCanvas.getContext("2d");

    // Process image
    tempCanvas.width = 28;
    tempCanvas.height = 28;

    // Draw source image
    tempCtx.drawImage(imageSource, 0, 0, 28, 28);

    // Get image data
    const imageData = tempCtx.getImageData(0, 0, 28, 28);
    const data = imageData.data;

    // Preprocess image (invert colors and threshold)
    for (let i = 0; i < data.length; i += 4) {
      const avg = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const inverted = 255 - avg;
      const threshold = inverted < 50 ? 0 : inverted;
      data[i] = data[i + 1] = data[i + 2] = threshold;
      data[i + 3] = 255;
    }

    tempCtx.putImageData(imageData, 0, 0);

    // Convert to blob
    const blob = await new Promise((resolve) =>
      tempCanvas.toBlob(resolve, "image/png")
    );

    // Send to backend
    const formData = new FormData();
    formData.append("image", blob, "digit.png");

    const response = await fetch("http://localhost:5000/predict", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Server error: ${response.status} - ${errorText}`);
    }

    const responseData = await response.json(); // Changed variable name

    // Validate response structure
    if (
      typeof responseData.prediction === "undefined" ||
      typeof responseData.confidence === "undefined"
    ) {
      throw new Error("Invalid server response format");
    }

    showResult(
      `Predicted: ${responseData.prediction} (${(
        responseData.confidence * 100
      ).toFixed(1)}% confidence)`
    );
  } catch (error) {
    console.error("Full error:", error);
    showResult(`Error: ${error.message}`);
  } finally {
    showLoading(false);
  }
}

// Camera capture handler
document.getElementById("capture").addEventListener("click", () => {
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = video.videoWidth;
  tempCanvas.height = video.videoHeight;
  tempCanvas.getContext("2d").drawImage(video, 0, 0);
  predictImage(tempCanvas);
});

// Drawing prediction handler
function predictDrawing() {
  predictImage(drawCanvas);
}

// UI functions
function showLoading(show) {
  document.getElementById("loading").style.display = show
    ? "block"
    : "none";
}

function showResult(text) {
  document.getElementById("result").textContent = text;
}

// Tab functionality
function openTab(evt, tabName) {
  const tabcontent = document.getElementsByClassName("tabcontent");
  for (let i = 0; i < tabcontent.length; i++) {
    tabcontent[i].style.display = "none";
  }

  const tablinks = document.getElementsByClassName("tablinks");
  for (let i = 0; i < tablinks.length; i++) {
    tablinks[i].className = tablinks[i].className.replace(" active", "");
  }

  document.getElementById(tabName).style.display = "block";
  evt.currentTarget.className += " active";
}