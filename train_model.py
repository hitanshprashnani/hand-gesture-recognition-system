# train_model.py
import os
import cv2
import numpy as np
from tkinter import messagebox
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split
from utils import threaded

class ProgressCallback(Callback):
    def __init__(self, epochs, progress_widget, status_label):
        super().__init__()
        self.epochs = epochs
        self.progress = progress_widget
        self.status_label = status_label

    def on_epoch_begin(self, epoch, logs=None):
        try:
            self.status_label.config(text=f"Training: epoch {epoch+1}/{self.epochs}")
        except Exception:
            pass

    def on_epoch_end(self, epoch, logs=None):
        val = int((epoch + 1) / self.epochs * 100)
        try:
            self.progress['value'] = val
        except Exception:
            pass
        acc = logs.get('accuracy') if logs else None
        try:
            if acc is not None:
                self.status_label.config(text=f"Epoch {epoch+1}/{self.epochs} completed. Acc: {acc:.3f}")
            else:
                self.status_label.config(text=f"Epoch {epoch+1}/{self.epochs} completed.")
        except Exception:
            pass

@threaded
def train_model(dataset_dir, model_file, labels_file, status_label, progress):
    if not os.path.exists(dataset_dir):
        messagebox.showerror("Error", "No dataset found. Please collect gestures first.")
        return

    status_label.config(text="Loading gesture images...")
    gestures = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    if not gestures:
        messagebox.showerror("Error", "No gesture folders found.")
        return

    gesture_map = {gesture: idx for idx, gesture in enumerate(gestures)}

    x, y = [], []
    for gesture in gestures:
        path = os.path.join(dataset_dir, gesture)
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            try:
                img = cv2.resize(img, (64,64))
            except Exception:
                continue
            x.append(img)
            y.append(gesture_map[gesture])

    if len(x) == 0:
        messagebox.showerror("Error", "No valid images found in dataset.")
        return

    x = np.array(x).reshape(-1,64,64,1) / 255.0
    y = to_categorical(y, num_classes=len(gestures))

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    status_label.config(text="Starting training...")
    progress['value'] = 5

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(len(gestures), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    epochs = 10
    callback = ProgressCallback(epochs=epochs, progress_widget=progress, status_label=status_label)

    try:
        model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test), callbacks=[callback], verbose=1)
    except Exception as e:
        messagebox.showerror("Error", f"Training failed: {e}")
        return

    try:
        model.save(model_file)
        with open(labels_file, "w") as f:
            f.write("\n".join(gestures))
        progress['value'] = 100
        status_label.config(text="Training complete! Model saved.")
        messagebox.showinfo("Success", "Gesture model trained successfully!")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save model/labels: {e}")
