import os

# IMPORTANT: Must be set BEFORE importing TensorFlow
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Create upload folder if not exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained model
MODEL_PATH = r"C:\Users\asus\Desktop\MCA\3rd Sem\MINOR PROJECT\TeaLeaf\InceptionV3_model_Adam_Tea.h5"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# Define class labels
class_names = [
    'algal_spot',
    'brown_blight',
    'gray_blight',
    'healthy',
    'helopeltis',
    'red_spot'
]

# Recommendations
recommendations = {
    'algal_spot': 'Apply copper-based fungicides (e.g., copper oxychloride). Avoid excessive leaf wetness and improve air circulation. Prune infected areas to limit spread.',
    
    'brown_blight': 'Remove and destroy affected leaves. Apply protective fungicides like mancozeb or copper oxychloride. Ensure proper drainage and avoid overcrowding of plants.',
    
    'gray_blight': 'Use systemic fungicides such as thiophanate-methyl or carbendazim. Prune and destroy infected leaves. Maintain field sanitation and avoid excess nitrogen fertilization.',
    
    'healthy': 'No action needed. Continue regular monitoring and maintain good agronomic practices, including balanced fertilization and pest control.',
    
    'helopeltis': 'Spray insecticides such as imidacloprid or neem-based formulations. Monitor regularly for nymphs and adults. Use yellow sticky traps and encourage natural predators.',
    
    'red_spot': 'Apply recommended fungicides like chlorothalonil or mancozeb. Improve drainage and avoid overhead irrigation to reduce leaf wetness. Remove affected leaves.'
}

# Preprocess input image
def preprocess_image(image):
    # Convert image to RGB
    image = image.convert('RGB')
    
    # Resize
    image = image.resize((224, 224))
    
    # Convert to NumPy array and normalize
    image = np.array(image, dtype=np.float32) / 255.0
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image


@app.route('/', methods=['GET', 'POST'])
def index():

    prediction = None
    confidence = None
    image_filename = None
    recommendation = None

    if request.method == 'POST':

        file = request.files.get('file')

        if file and file.filename != '':

            # Generate unique filename
            filename = str(uuid.uuid4()) + ".jpg"

            filepath = os.path.join(
                app.config['UPLOAD_FOLDER'],
                filename
            )

            # Save uploaded image
            file.save(filepath)

            image_filename = filename

            try:
                # Open image
                img = Image.open(filepath)

                # Preprocess
                processed = preprocess_image(img)

                # Predict
                preds = model.predict(processed, verbose=0)

                # Get prediction index
                pred_index = np.argmax(preds[0])

                # Get class name
                prediction = class_names[pred_index]

                # Get confidence
                confidence = round(
                    float(np.max(preds[0])) * 100,
                    2
                )

                # Get recommendation
                recommendation = recommendations[prediction]

            except Exception as e:
                print("Prediction error:", e)
                prediction = "Error"
                confidence = None
                recommendation = "Unable to process the image."

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        image_filename=image_filename,
        recommendation=recommendation
    )


if __name__ == '__main__':
    app.run(debug=True)