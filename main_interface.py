# main_interface.py
from tkinter import *
from tkinter import ttk
from collect_data import collect_data
from train_model import train_model
from predict_live import predict_live

# Configuration
dataset_dir = "dataset"
model_file = "gesture_model.h5"
labels_file = "gestures.txt"

# GUI setup
root = Tk()
root.title("Hand Gesture Recognition System")
root.geometry("1000x680")
root.config(bg="#1e1e1e")

running_flag = [False]

Label(root, text="Gesture Recognition", font=("Arial", 24, "bold"), fg="white", bg="#1e1e1e").pack(pady=12)

# main frame to hold camera (left) and controls (right)
main_frame = Frame(root, bg="#1e1e1e")
main_frame.pack(fill=BOTH, expand=True, padx=12, pady=6)

# Camera label (embedded preview)
camera_frame = Frame(main_frame, bg="#000")
camera_frame.pack(side=LEFT, padx=8, pady=8, fill=BOTH, expand=True)
camera_label = Label(camera_frame, bg="black")
camera_label.pack(fill=BOTH, expand=True, padx=4, pady=4)

# Controls on right
control_frame = Frame(main_frame, bg="#1e1e1e")
control_frame.pack(side=RIGHT, fill=Y, padx=8, pady=8)

# Input field for gesture names
Label(control_frame, text="Enter Gestures (comma-separated):", bg="#1e1e1e", fg="white").pack(anchor='w', pady=(6,2))
labels_entry = Entry(control_frame, width=35)
labels_entry.insert(0, "Hello, Thanks, Yes, No, Victory")
labels_entry.pack(pady=4)

# Status label and progress bar
status_label = Label(control_frame, text="Ready", fg="white", bg="#1e1e1e", font=("Arial", 11))
status_label.pack(pady=(8,4))

progress = ttk.Progressbar(control_frame, orient=HORIZONTAL, length=260, mode='determinate')
progress.pack(pady=6)

# Buttons
Button(control_frame, text="Collect Gesture Data", font=("Arial", 12), width=26,
       command=lambda: collect_data(dataset_dir, labels_entry, status_label, camera_label, running_flag),
       bg="#3498db", fg="white").pack(pady=6)

Button(control_frame, text="Train Model", font=("Arial", 12), width=26,
       command=lambda: train_model(dataset_dir, model_file, labels_file, status_label, progress),
       bg="#27ae60", fg="white").pack(pady=6)

Button(control_frame, text="Live Gesture Prediction", font=("Arial", 12), width=26,
       command=lambda: predict_live(model_file, labels_file, status_label, camera_label, running_flag),
       bg="#e67e22", fg="white").pack(pady=6)

Button(control_frame, text="Exit", font=("Arial", 12), width=26, command=root.quit,
       bg="#c0392b", fg="white").pack(pady=12)

Label(root, text="Developed by Hitansh Prashnani", bg="#1e1e1e", fg="#888").pack(side=BOTTOM, pady=6)

root.mainloop()

