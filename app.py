import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable OneDNN if needed
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable GPU

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import tensorflow as tf

tf.config.optimizer.set_jit(True)  # Enable XLA JIT for faster inference

app = Flask(__name__)
CORS(app)

# Load model
model = tf.keras.models.load_model('mnist_cnn.keras')

def preprocess_image(image):
    img = image.convert('L')  # Convert to grayscale
    img = Image.eval(img, lambda x: 255 - x)  # Invert colors
    img = img.resize((28, 28))
    
    img_array = np.array(img)
    img_array = np.where(img_array < 50, 0, img_array)
    img_array = img_array.astype('float32') / 255.0
    
    return img_array.reshape(1, 28, 28, 1)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
        
    try:
        file = request.files['image']
        img = Image.open(io.BytesIO(file.read()))
        processed_img = preprocess_image(img)
        
        prediction = model.predict(processed_img)
        confidence = np.max(prediction)
        predicted_digit = int(np.argmax(prediction))
        
        return jsonify({
            'prediction': predicted_digit,
            'confidence': float(confidence)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)


# Kill a port
# lsof -i :5000
# kill -9 <PID>
