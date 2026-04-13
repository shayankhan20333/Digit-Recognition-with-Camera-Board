# Digit Recognition With Python

A Flask web application that recognizes handwritten digits using a trained TensorFlow/Keras convolutional neural network. The project provides a browser interface for drawing digits on a canvas or capturing them through a camera, then sends the image to a Python backend for MNIST-style digit prediction.

## Overview

This project combines a simple web UI with a trained CNN model:

- Draw a digit directly in the browser on a black canvas.
- Capture a digit from the device camera.
- Send the image to a Flask API as a multipart upload.
- Preprocess the image into a 28 x 28 grayscale tensor.
- Run inference with the saved `mnist_cnn.keras` model.
- Return the predicted digit and confidence score as JSON.

The model is trained on the MNIST dataset, so the application works best when the input resembles MNIST digits: a centered white digit on a black background.

## Features

- Handwritten digit prediction for digits `0` through `9`
- Canvas-based drawing mode
- Camera capture mode
- Flask REST endpoint for prediction
- TensorFlow/Keras CNN model
- MNIST training script with data augmentation
- Early stopping and learning rate scheduling during training
- Lightweight HTML, CSS, and JavaScript frontend

## Project Structure

```text
.
├── app.py                  # Flask application and prediction endpoint
├── mnist_cnn.keras         # Trained Keras model used for inference
├── model/
│   └── CNN.py              # CNN training script for MNIST
├── static/
│   ├── favicon.ico
│   ├── script.js           # Camera, drawing, and prediction request logic
│   └── style.css           # Frontend styling
├── templates/
│   └── index.html          # Main web page template
└── README.md               # Project documentation
```

## Tech Stack

- Python
- Flask
- Flask-CORS
- TensorFlow/Keras
- NumPy
- Pillow
- Matplotlib
- HTML
- CSS
- JavaScript

## Prerequisites

Install a Python version supported by your TensorFlow installation. Python 3.10+ is recommended for most modern environments.

You will also need:

- `pip`
- A browser with JavaScript enabled
- Camera permission in the browser if you want to use camera mode

## Installation

Clone or open the project directory, then create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install flask flask-cors tensorflow pillow numpy matplotlib
```

The repository currently includes the trained model file:

```text
mnist_cnn.keras
```

Keep this file in the project root unless you also update the path in `app.py`.

## Running the Application

Start the Flask server from the project root:

```bash
python app.py
```

By default, the app runs on:

```text
http://localhost:5000
```

Open that URL in your browser.

## How to Use

### Drawing Mode

1. Open the app in the browser.
2. Select the `Draw` tab.
3. Draw a digit in white on the black canvas.
4. Click `Predict Drawing`.
5. View the predicted digit and confidence score.
6. Click `Clear` before drawing another digit.

### Camera Mode

1. Open the app in the browser.
2. Allow camera access when prompted.
3. Select the `Camera` tab.
4. Center a high-contrast handwritten digit in the camera view.
5. Click the camera preview to capture and predict.

For best results, use a white digit on a dark background and keep the digit centered.

## API Reference

### `GET /`

Renders the main browser interface.

### `POST /predict`

Accepts an image upload and returns the model prediction.

Request format:

- Content type: `multipart/form-data`
- File field name: `image`

Example:

```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@digit.png"
```

Successful response:

```json
{
  "prediction": 7,
  "confidence": 0.9824
}
```

Error response:

```json
{
  "error": "No image provided"
}
```

## Image Preprocessing

Before prediction, the backend performs the following preprocessing steps in `app.py`:

1. Converts the image to grayscale.
2. Inverts the image colors.
3. Resizes the image to `28 x 28` pixels.
4. Applies a low-value threshold to reduce noise.
5. Normalizes pixel values to the range `0.0` to `1.0`.
6. Reshapes the image to `(1, 28, 28, 1)` for model inference.

The frontend also performs a lightweight preprocessing pass before uploading canvas or camera captures.

## Training the Model

The training script is located at:

```text
model/CNN.py
```

Run it from the project root:

```bash
python model/CNN.py
```

The script:

- Loads the MNIST dataset from `tensorflow.keras.datasets`.
- Normalizes images to the `0.0` to `1.0` range.
- Applies data augmentation with rotation, zoom, width shift, height shift, and shear.
- Builds a CNN with convolution, batch normalization, max pooling, dropout, and dense layers.
- Uses early stopping and learning rate reduction callbacks.
- Saves the trained model as `mnist_cnn.keras`.
- Plots training and validation accuracy/loss curves.

Running the training script will overwrite the existing `mnist_cnn.keras` file in the project root.

## Model Architecture

The CNN defined in `model/CNN.py` uses:

- 3 convolution blocks with `Conv2D`, `BatchNormalization`, `MaxPooling2D`, and `Dropout`
- A flattened feature layer
- A dense hidden layer with L2 regularization
- A final softmax layer with 10 output classes

The output class corresponds to the predicted digit from `0` to `9`.

## Configuration Notes

The application sets several TensorFlow-related environment variables in `app.py`:

```python
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
```

`CUDA_VISIBLE_DEVICES = "-1"` disables GPU usage for inference. Remove or change this line only if you want TensorFlow to use an available GPU.

The Flask development server is configured to run on all interfaces:

```python
app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
```

The frontend currently posts prediction requests to:

```text
http://localhost:5000/predict
```

If you serve the app from another hostname or device, update the fetch URL in `static/script.js`.

For production deployment, use a production WSGI server and disable debug mode.

## Troubleshooting

### `ModuleNotFoundError`

Install the required dependencies:

```bash
pip install flask flask-cors tensorflow pillow numpy matplotlib
```

### `No image provided`

The `/predict` endpoint requires a multipart file field named `image`.

### Camera does not open

Make sure the browser has camera permission. Some browsers restrict camera access unless the page is served from `localhost` or HTTPS.

### Predictions are inaccurate

Try the following:

- Draw a single digit only.
- Use a white digit on a black background.
- Center the digit.
- Avoid thin or very small strokes.
- Clear the canvas between predictions.

### Port `5000` is already in use

Find and stop the process using port `5000`, or change the port in `app.py`.

On Linux/macOS:

```bash
lsof -i :5000
kill -9 <PID>
```

## Future Improvements

- Add a `requirements.txt` file for reproducible dependency installation.
- Add automated tests for the Flask prediction endpoint.
- Improve client-side preprocessing and digit centering.
- Add model confidence visualization for all digit classes.
- Add upload support for local image files.
- Package the project for easier deployment.

## License

No license file is currently included. Add a license before distributing or publishing the project.
