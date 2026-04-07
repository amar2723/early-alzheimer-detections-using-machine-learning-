import os
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, Flatten, Dense

def create_dummy_model(save_path):
    model = Sequential([
        Input(shape=(224,224,3)),
        Conv2D(8,(3,3),activation='relu'),
        MaxPool2D((2,2)),
        Conv2D(16,(3,3),activation='relu'),
        MaxPool2D((2,2)),
        Flatten(),
        Dense(64,activation='relu'),
        Dense(3,activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    model.save(save_path)
    return model

class AlzheimerModel:
    def __init__(self, model_path='models/alzheimer_model.h5', create_dummy_if_missing=False):
        self.model_path = model_path
        if not os.path.isabs(self.model_path):
            self.model_path = os.path.abspath(self.model_path)
        if not os.path.exists(self.model_path):
            if create_dummy_if_missing:
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                create_dummy_model(self.model_path)
            else:
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")
        try:
            self.model = load_model(self.model_path)
        except PermissionError as e:
            raise PermissionError(f"Permission denied reading model file: {self.model_path}") from e
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}") from e
