# collect_data.py
import os
import cv2
import numpy as np
import mediapipe as mp
from tkinter import Toplevel, Button, Label, messagebox
from PIL import Image, ImageTk

IMAGES_PER_GESTURE = 100  # default images per gesture
PADDING_RATIO = 0.10       # 10% padding around tight crop
DISPLAY_DELAY_MS = 30      # approx ~30 FPS display update

def collect_data(dataset_dir, labels_entry, status_label, camera_label, running_flag):
    # Prevent multiple camera sessions (block behavior)
    if running_flag and running_flag[0]:
        messagebox.showwarning("Warning", "Camera already in use. Stop current process first.")
        return

    gestures_raw = labels_entry.get().strip()
    if not gestures_raw:
        messagebox.showerror("Error", "Please enter gesture names first (comma-separated).")
        return

    gestures = [g.strip() for g in gestures_raw.split(",") if g.strip()]
    if not gestures:
        messagebox.showerror("Error", "No valid gestures found.")
        return

    # Ensure dataset directories exist
    for g in gestures:
        os.makedirs(os.path.join(dataset_dir, g), exist_ok=True)

    # Popup control window
    ctrl = Toplevel()
    ctrl.title("Collect Gesture Data")
    ctrl.geometry("400x220")
    ctrl.resizable(False, False)

    heading = Label(ctrl, text="Collect Gesture Data (MediaPipe)", font=("Arial", 12, "bold"))
    heading.pack(pady=(8, 4))

    gesture_idx = 0
    # counts stores number of existing images per gesture (keeps sequential naming)
    counts = {g: len([f for f in os.listdir(os.path.join(dataset_dir, g))
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) for g in gestures}
    # current count is counts[gestures[gesture_idx]]

    info_label = Label(ctrl, text=f"Gesture: {gestures[gesture_idx]}", font=("Arial", 11))
    info_label.pack(pady=(4, 2))

    progress_label = Label(ctrl, text=f"Images: {counts[gestures[gesture_idx]]}/{IMAGES_PER_GESTURE}", font=("Arial", 10))
    progress_label.pack(pady=(0, 6))

    status_label_ctrl = Label(ctrl, text="Press Capture (or 'C'), Next (or 'N'), Quit (or 'Q')", font=("Arial", 9))
    status_label_ctrl.pack(pady=(0, 8))

    # Mark camera in use
    running_flag[0] = True

    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        for i in range(1, 4):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                break
    if not cap.isOpened():
        running_flag[0] = False
        messagebox.showerror("Error", "Cannot open webcam.")
        try:
            ctrl.destroy()
        except:
            pass
        return

    # MediaPipe hands (single hand for collection)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=1,
                           min_detection_confidence=0.5,
                           min_tracking_confidence=0.5)

    # last cropped ROI (grayscale 64x64) to be saved on capture
    last_roi = {'img': None}  # dict so inner function can modify

    def stop_and_cleanup():
        # Close resources and UI, unbind keys
        try:
            hands.close()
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
        # unbind keys
        root = camera_label.winfo_toplevel()
        try:
            root.unbind_all('<Key-c>')
            root.unbind_all('<Key-C>')
            root.unbind_all('<Key-n>')
            root.unbind_all('<Key-N>')
            root.unbind_all('<Key-q>')
            root.unbind_all('<Key-Q>')
        except Exception:
            pass
        running_flag[0] = False
        status_label.config(text="Data collection stopped.")

    def capture_now():
        # Save last_roi if available
        nonlocal gesture_idx
        if last_roi['img'] is None:
            status_label.config(text="No hand detected — cannot capture.")
            status_label_ctrl.config(text="No hand detected — move hand into view.")
            return

        g = gestures[gesture_idx]
        save_dir = os.path.join(dataset_dir, g)
        # sequential filename
        cnt = counts[g]
        filename = f"img_{cnt+1}.jpg"
        save_path = os.path.join(save_dir, filename)
        try:
            cv2.imwrite(save_path, last_roi['img'])
            counts[g] += 1
            progress_label.config(text=f"Images: {counts[g]}/{IMAGES_PER_GESTURE}")
            status_label.config(text=f"Captured {g}: {counts[g]}/{IMAGES_PER_GESTURE}")
            status_label_ctrl.config(text="Captured image.")
        except Exception as e:
            status_label.config(text=f"Failed to save: {e}")
            status_label_ctrl.config(text="Save failed.")

    def next_gesture():
        nonlocal gesture_idx
        # Move to next gesture immediately (N1 behavior), keep existing images
        if gesture_idx < len(gestures) - 1:
            gesture_idx += 1
            info_label.config(text=f"Gesture: {gestures[gesture_idx]}")
            progress_label.config(text=f"Images: {counts[gestures[gesture_idx]]}/{IMAGES_PER_GESTURE}")
            status_label.config(text=f"Switched to {gestures[gesture_idx]}")
            status_label_ctrl.config(text="Switched gesture (N pressed).")
        else:
            # last gesture reached
            status_label_ctrl.config(text="Already at last gesture.")
            status_label.config(text="Already at last gesture.")

    def on_key_c(event=None):
        capture_now()

    def on_key_n(event=None):
        next_gesture()

    def on_key_q(event=None):
        stop_and_cleanup()

    # Buttons (KB3: keep button with "(Press C)" hint)
    capture_btn = Button(ctrl, text="Capture Image (Press C)", width=36, bg="#3498db", fg="white",
                         command=capture_now)
    capture_btn.pack(pady=(6, 4))

    next_btn = Button(ctrl, text="Next Gesture (Press N)", width=36, command=next_gesture)
    next_btn.pack(pady=(0, 4))

    stop_btn = Button(ctrl, text="Stop (Press Q)", width=36, bg="#c0392b", fg="white", command=stop_and_cleanup)
    stop_btn.pack(pady=(0, 6))

    # Bind keys on root so they work even if popup not focused
    root = camera_label.winfo_toplevel()
    root.bind_all('<Key-c>', lambda e: on_key_c())
    root.bind_all('<Key-C>', lambda e: on_key_c())
    root.bind_all('<Key-n>', lambda e: on_key_n())
    root.bind_all('<Key-N>', lambda e: on_key_n())
    root.bind_all('<Key-q>', lambda e: on_key_q())
    root.bind_all('<Key-Q>', lambda e: on_key_q())

    # Main update/display loop
    def update_loop():
        if not running_flag[0]:
            return

        ret, frame = cap.read()
        if not ret:
            camera_label.after(DISPLAY_DELAY_MS, update_loop)
            return

        h_frame, w_frame = frame.shape[:2]

        # Process with MediaPipe (RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # Prepare display (FIT mode into camera_label)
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

        # Canvas where we draw the frame_disp (keeps aspect ratio)
        canvas = np.zeros((label_h, label_w, 3), dtype=np.uint8)
        canvas[pad_y:pad_y + disp_h, pad_x:pad_x + disp_w] = frame_disp

        detected = False
        last_roi['img'] = None  # reset each frame until found

        if results.multi_hand_landmarks:
            # since max_num_hands=1, take the first
            hand_landmarks = results.multi_hand_landmarks[0]
            xs = [int(l.x * w_frame) for l in hand_landmarks.landmark]
            ys = [int(l.y * h_frame) for l in hand_landmarks.landmark]

            if xs and ys:
                x_min, x_max = max(0, min(xs)), min(w_frame - 1, max(xs))
                y_min, y_max = max(0, min(ys)), min(h_frame - 1, max(ys))

                # padding P1=10%
                w_box = x_max - x_min
                h_box = y_max - y_min
                pad_w = int(w_box * PADDING_RATIO)
                pad_h = int(h_box * PADDING_RATIO)

                x1 = max(0, x_min - pad_w)
                y1 = max(0, y_min - pad_h)
                x2 = min(w_frame, x_max + pad_w)
                y2 = min(h_frame, y_max + pad_h)

                # crop ROI in original frame coords
                roi = frame[y1:y2, x1:x2]
                if roi is not None and roi.size != 0:
                    try:
                        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        roi_resized = cv2.resize(roi_gray, (64, 64))
                        last_roi['img'] = roi_resized
                        detected = True
                    except Exception:
                        last_roi['img'] = None
                        detected = False

                # draw green bbox on display canvas at scaled coordinates
                x1d = int(x1 * scale) + pad_x
                y1d = int(y1 * scale) + pad_y
                x2d = int(x2 * scale) + pad_x
                y2d = int(y2 * scale) + pad_y
                cv2.rectangle(canvas, (x1d, y1d), (x2d, y2d), (0, 255, 0), 2)
        else:
            # no hand detected — draw message
            cv2.putText(canvas, "No hand detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # update camera_label with canvas image
        try:
            imgtk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
            camera_label.imgtk = imgtk
            camera_label.configure(image=imgtk)
        except Exception:
            pass

        # update status text (main UI status_label already used)
        if detected:
            status_label_ctrl.config(text="Hand detected — press Capture (or 'C') to save.")
        else:
            status_label_ctrl.config(text="No hand detected — adjust lighting/position.")

        # If the current gesture reached the required number, auto-advance to next gesture
        cur_g = gestures[gesture_idx]
        if counts[cur_g] >= IMAGES_PER_GESTURE:
            # advance automatically
            if gesture_idx < len(gestures) - 1:
                gesture_idx_local = gesture_idx + 1
                # update outer gesture_idx variable via nonlocal shadowing
                # (we will assign after loop to avoid nested assignment confusion)
                # but Python allows nonlocal if declared; instead set via wrapper below
                def advance():
                    nonlocal gesture_idx
                    gesture_idx = gesture_idx_local
                    info_label.config(text=f"Gesture: {gestures[gesture_idx]}")
                    progress_label.config(text=f"Images: {counts[gestures[gesture_idx]]}/{IMAGES_PER_GESTURE}")
                    status_label.config(text=f"Auto-advanced to {gestures[gesture_idx]}")
                advance()
            else:
                # finished all gestures
                status_label_ctrl.config(text="All gestures completed.")
                status_label.config(text="Collection complete.")
                stop_and_cleanup = stop_and_cleanup if 'stop_and_cleanup' in locals() else None
                # call cleanup
                try:
                    hands.close()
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
                running_flag[0] = False
                return

        # schedule next frame
        camera_label.after(DISPLAY_DELAY_MS, update_loop)

    # Start display loop
    update_loop()
    status_label.config(text="Collecting gesture data (MediaPipe).")