# model.py
import os
import logging
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, Flatten, Dense
from tensorflow.keras import backend as K

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
DEFAULT_MODEL_FILENAME = "alzheimer_model.h5"
MODEL_PATH = os.path.join(MODELS_DIR, DEFAULT_MODEL_FILENAME)


def ensure_models_dir():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR, exist_ok=True)
        logger.info(f"Created models directory at: {MODELS_DIR}")


def create_dummy_model(save_path):
    """Create and save a tiny Keras model for UI/testing purposes only."""
    logger.info("Creating a dummy model (for testing only).")
    model = Sequential([
        Input(shape=(224, 224, 3)),
        Conv2D(8, (3, 3), activation="relu"),
        MaxPool2D((2, 2)),
        Conv2D(16, (3, 3), activation="relu"),
        MaxPool2D((2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(3, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.save(save_path)
    logger.info(f"Dummy model saved to: {save_path}")
    K.clear_session()
    return save_path


class AlzheimerModel:
    def __init__(self, model_path=None, create_dummy_if_missing=False):
        ensure_models_dir()
        self.model_path = model_path or MODEL_PATH
        self.model = None
        self.logger = logger
        self.create_dummy_if_missing = create_dummy_if_missing
        self.load_model()

    def load_model(self):
        if not os.path.exists(self.model_path):
            msg = f"Model file not found at: {self.model_path}"
            self.logger.warning(msg)
            if self.create_dummy_if_missing:
                # create a small dummy model so app can run (not for real predictions)
                create_dummy_model(self.model_path)
            else:
                raise FileNotFoundError(msg)
        try:
            self.model = load_model(self.model_path)
            self.logger.info(f"Loaded model from: {self.model_path}")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    # Example preprocessing/predict stubs
    def preprocess_2d_image(self, pil_img):
        from tensorflow.keras.preprocessing import image
        import numpy as np
        pil_img = pil_img.convert("RGB").resize((224, 224))
        arr = image.img_to_array(pil_img) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict_2d(self, pil_img):
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        x = self.preprocess_2d_image(pil_img)
        preds = self.model.predict(x, verbose=0)[0]
        class_idx = int(preds.argmax())
        # Simple mapping — change to your classes
        classes = ["Non Demented", "Very Mild Dementia", "Mild Dementia"]
        return {"class_idx": class_idx, "class_name": classes[class_idx], "confidence": float(preds[class_idx]), "probs": [float(p) for p in preds]}
