import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, Flatten, Dense

models_dir = os.path.join(os.getcwd(), "models")
os.makedirs(models_dir, exist_ok=True)
save_path = os.path.join(models_dir, "alzheimer_model.h5")

model = Sequential([
    Input(shape=(224,224,3)),
    Conv2D(8,(3,3),activation="relu"),
    MaxPool2D((2,2)),
    Conv2D(16,(3,3),activation="relu"),
    MaxPool2D((2,2)),
    Flatten(),
    Dense(64,activation="relu"),
    Dense(3,activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy")
model.save(save_path)
print("Dummy model created at:", save_path)
