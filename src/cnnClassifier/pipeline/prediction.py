
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import os


class PredictionPipeline:

    def __init__(self, filename):
        self.filename = filename

    def predict(self):

        # Load the fine-tuned model
        model = load_model(
            os.path.join("artifacts", "training", "phase2_model.h5")
        )

        # Load input image
        test_image = image.load_img(
            self.filename,
            target_size=(224, 224)
        )

        # Convert image into array
        test_image = image.img_to_array(test_image)

        # Add batch dimension
        test_image = np.expand_dims(test_image, axis=0)

        # Apply VGG16 preprocessing
        test_image = preprocess_input(test_image)

        # Make prediction
        result = model.predict(test_image, verbose=0)

        # Get predicted class index
        predicted_index = np.argmax(result, axis=1)[0]

        # Class names (must match train_generator.class_indices)
        class_names = [
            "adenocarcinoma",
            "large.cell.carcinoma",
            "normal",
            "squamous.cell.carcinoma"
        ]

        prediction = class_names[predicted_index]

        return [{
            "image": prediction
        }]
