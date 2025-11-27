# predict_live.py
import os
import cv2
import numpy as np
import threading
from collections import deque, Counter
from tkinter import Toplevel, Button, Label, messagebox
from PIL import Image, ImageTk

# media pipe import (must be installed)
try:
    import mediapipe as mp
except Exception as e:
    mp = None

from tensorflow.keras.models import load_model

# thresholds (T2)
GREEN_THRESHOLD = 0.80
YELLOW_THRESHOLD = 0.50

# smoothing buffer size (last N predictions per detected hand)
SMOOTHING_WINDOW = 5

def predict_live(model_file, labels_file, status_label, camera_label, running_flag):
    """
    Starts embedded live prediction using MediaPipe hands.
    - model_file: path to .h5 Keras model
    - labels_file: newline-separated gesture labels
    - status_label: Tk Label for status messages
    - camera_label: Tk Label widget used for embedded video
    - running_flag: list-like [False] shared flag to block duplicate cameras
    """

    # Guard: prevent duplicate instances (block behavior)
    if running_flag and running_flag[0]:
        messagebox.showwarning("Warning", "Prediction already running.")
        return

    # Check mediapipe installed
    if mp is None:
        messagebox.showerror("Error", "MediaPipe is not installed. Run `pip install mediapipe` and try again.")
        return

    # Validate model & labels
    if not os.path.exists(model_file) or not os.path.exists(labels_file):
        messagebox.showerror("Error", "Model or labels not found. Please train the model first.")
        return

    try:
        model = load_model(model_file)
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load model: {e}")
        return

    with open(labels_file, "r") as f:
        gestures = [line.strip() for line in f.readlines() if line.strip()]
    if not gestures:
        messagebox.showerror("Error", "Labels file is empty.")
        return

    # Open camera (try multiple indices)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        for i in range(1, 4):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                break
    if not cap.isOpened():
        messagebox.showerror("Error", "Cannot open webcam.")
        return

    # Mark as running (blocks other features)
    if running_flag is not None:
        running_flag[0] = True

    # UI control window
    ctrl = Toplevel()
    ctrl.title("Live Prediction")
    ctrl.geometry("380x170")
    ctrl.resizable(False, False)

    pred_summary = Label(ctrl, text="Predictions: -", font=("Arial", 12))
    pred_summary.pack(pady=(8, 4))
    stop_btn = Button(ctrl, text="Stop (or press 'q')", fg="red", width=34)
    stop_btn.pack(pady=(4, 8))

    # Mediapipe setup
    mp_hands = mp.solutions.hands
    hands_detector = mp_hands.Hands(static_image_mode=False,
                                    max_num_hands=2,
                                    min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)

    shared = {
        "cap": cap,
        "running": True,
        "lock": threading.Lock(),
        # smoothing buffers keyed by hand index (0 or 1)
        "buffers": {0: deque(maxlen=SMOOTHING_WINDOW), 1: deque(maxlen=SMOOTHING_WINDOW)},
        # store last displayed info per hand
        "display_info": {0: None, 1: None},
    }

    # Stop function
    def stop_prediction():
        shared["running"] = False
        try:
            hands_detector.close()
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass
        try:
            ctrl.destroy()
        except Exception:
            pass
        try:
            camera_label.config(image='')
            camera_label.imgtk = None
        except Exception:
            pass
        if running_flag is not None:
            running_flag[0] = False
        status_label.config(text="Prediction stopped.")
        root = camera_label.winfo_toplevel()
        try:
            root.unbind_all('<Key-q>')
            root.unbind_all('<Key-Q>')
        except Exception:
            pass

    stop_btn.config(command=stop_prediction)
    root = camera_label.winfo_toplevel()
    root.bind_all('<Key-q>', lambda e: stop_prediction())
    root.bind_all('<Key-Q>', lambda e: stop_prediction())

    # helper: compute bbox from landmarks with small padding (P1 = 10%)
    def landmarks_to_bbox(landmarks, image_w, image_h, padding_ratio=0.10):
        xs = [int(l.x * image_w) for l in landmarks]
        ys = [int(l.y * image_h) for l in landmarks]
        if not xs or not ys:
            return None
        x_min, x_max = max(0, min(xs)), min(image_w - 1, max(xs))
        y_min, y_max = max(0, min(ys)), min(image_h - 1, max(ys))
        w = x_max - x_min
        h = y_max - y_min
        pad_w = int(w * padding_ratio)
        pad_h = int(h * padding_ratio)
        x1 = max(0, x_min - pad_w)
        y1 = max(0, y_min - pad_h)
        x2 = min(image_w, x_max + pad_w)
        y2 = min(image_h, y_max + pad_h)
        return (x1, y1, x2 - x1, y2 - y1)  # x,y,w,h

    # worker: run model.predict on ROI in background
    def predict_worker(input_img, hand_idx):
        # input_img expected shape (1,64,64,1)
        try:
            preds = model.predict(input_img, verbose=0)[0]
            idx = int(np.argmax(preds))
            conf = float(preds[idx])
            label = gestures[idx] if 0 <= idx < len(gestures) else "Unknown"
        except Exception:
            label = "Error"
            conf = 0.0

        # store into smoothing buffer
        buf = shared["buffers"].get(hand_idx)
        if buf is None:
            buf = deque(maxlen=SMOOTHING_WINDOW)
            shared["buffers"][hand_idx] = buf
        buf.append((label, conf))

    # smoothing & aggregate: returns (label, avg_conf)
    def smooth_buffer(buf):
        if not buf:
            return None, 0.0
        labels = [b[0] for b in buf]
        confs = [b[1] for b in buf]
        most_common = Counter(labels).most_common(1)[0][0]
        avg_conf = float(sum(confs) / len(confs))
        return most_common, avg_conf

    # main loop: detection + draw + schedule predictions
    def update_loop():
        if not shared["running"]:
            return

        ret, frame = cap.read()
        if not ret:
            camera_label.after(30, update_loop)
            return

        h_frame, w_frame = frame.shape[:2]

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        # Prepare display frame in FIT mode to camera_label
        label_widget = camera_label
        label_widget.update_idletasks()
        label_w = label_widget.winfo_width() or 640
        label_h = label_widget.winfo_height() or 480
        scale = min(label_w / w_frame, label_h / h_frame)
        disp_w = int(w_frame * scale)
        disp_h = int(h_frame * scale)
        frame_disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        pad_x = (label_w - disp_w) // 2
        pad_y = (label_h - disp_h) // 2

        detected_boxes = []  # will hold (bbox_in_orig, bbox_in_disp, hand_index_by_order)

        if results.multi_hand_landmarks:
            # iterate over detected hands (up to 2)
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):
                bbox = landmarks_to_bbox(hand_landmarks.landmark, w_frame, h_frame, padding_ratio=0.10)
                if bbox is None:
                    continue
                x, y, w, h = bbox
                # scale to display coords
                x_d = int(x * scale)
                y_d = int(y * scale)
                w_d = int(w * scale)
                h_d = int(h * scale)
                detected_boxes.append((bbox, (x_d, y_d, w_d, h_d), idx))

        # Draw boxes & prediction text on frame_disp
        # default copy
        canvas = np.zeros((label_h, label_w, 3), dtype=np.uint8)
        # draw frame_disp into canvas at pad offsets
        y0, y1 = pad_y, pad_y + frame_disp.shape[0]
        x0, x1 = pad_x, pad_x + frame_disp.shape[1]
        canvas[y0:y1, x0:x1] = frame_disp

        # For each detected hand, draw bbox and prediction (use smoothing results)
        display_texts = []
        for bbox_orig, bbox_disp, hand_idx in detected_boxes:
            x_o, y_o, w_o, h_o = bbox_orig
            x_d, y_d, w_d, h_d = bbox_disp

            # smooth buffer -> label + avg_conf
            buf = shared["buffers"].get(hand_idx, deque())
            label_s, avg_conf = smooth_buffer(buf)

            # determine color
            if label_s is None:
                color = (0, 0, 255)  # red
            else:
                if avg_conf >= GREEN_THRESHOLD:
                    color = (0, 255, 0)
                elif avg_conf >= YELLOW_THRESHOLD:
                    color = (0, 255, 255)
                else:
                    color = (0, 0, 255)

            # draw rectangle at display coords (offset by pad)
            cv2.rectangle(canvas, (pad_x + x_d, pad_y + y_d), (pad_x + x_d + w_d, pad_y + y_d + h_d), color, 2)

            # text above box (T-Above)
            text = "No prediction"
            if label_s is not None:
                text = f"{label_s} ({int(avg_conf*100)}%)"
            # compute text position (above box, not off-screen)
            tx = pad_x + x_d
            ty = max(10, pad_y + y_d - 8)
            # draw background for better readability
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 6, ty + 4), (0,0,0), -1)
            # draw text (white)
            cv2.putText(canvas, text, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # for summary display
            display_texts.append(text)

        # if no hands, show message
        if not detected_boxes:
            cv2.putText(canvas, "No hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        # convert to Tk image and display
        try:
            imgtk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
            camera_label.imgtk = imgtk
            camera_label.configure(image=imgtk)
        except Exception:
            pass

        # Launch predictions for each detected hand (background threads)
        for bbox_orig, bbox_disp, hand_idx in detected_boxes:
            x_o, y_o, w_o, h_o = bbox_orig
            # crop from original frame
            x1o = max(0, int(x_o))
            y1o = max(0, int(y_o))
            x2o = min(w_frame, int(x_o + w_o))
            y2o = min(h_frame, int(y_o + h_o))
            roi = frame[y1o:y2o, x1o:x2o]
            if roi is None or roi.size == 0:
                continue

            # preprocess to 64x64 grayscale for S1
            try:
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                roi_resized = cv2.resize(roi_gray, (64, 64))
                input_img = (roi_resized.reshape(1, 64, 64, 1) / 255.0).astype(np.float32)
            except Exception:
                continue

            # spawn prediction thread if not already running one for this hand
            if not shared["lock"].locked():
                def worker(idx=hand_idx, img=input_img):
                    with shared["lock"]:
                        predict_worker(img, idx)
                threading.Thread(target=worker, daemon=True).start()

        # update summary label on control window
        if display_texts:
            pred_summary.config(text=" | ".join(display_texts))
            status_label.config(text=" | ".join(display_texts))
        else:
            pred_summary.config(text="No hand detected")
            status_label.config(text="No hand detected")

        # schedule next frame (tweak delay for performance)
        camera_label.after(40, update_loop)  # ~25 FPS target depending on CPU

    # start loop
    update_loop()
    status_label.config(text="Live prediction started.")
