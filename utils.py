# utils.py
import cv2
import threading
import numpy as np
from PIL import Image, ImageTk

def threaded(fn):
    def wrapper(*args, **kwargs):
        thread = threading.Thread(target=fn, args=args, kwargs=kwargs)
        thread.daemon = True
        thread.start()
    return wrapper

# Start an embedded camera update loop inside a Tkinter Label.
# shared can include:
#  - 'cap' (internal)
#  - 'frame' (latest raw frame)
#  - 'running' (bool)
#  - 'fixed_box_size': (w,h) in display pixels desired (default 250,250)
#  - 'fixed_margin_right': px margin from right in display coords (default 50)
#  - 'fixed_v_align': 'center'|'top'|'bottom' (default 'center')
# After each update, shared['fixed_bbox'] will be set to bbox in ORIGINAL frame coords: (x,y,w,h)
def start_camera(label_widget, shared, camera_index=0):
    if shared.get('cap') is None:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            # try other indices
            for i in range(1, 4):
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    camera_index = i
                    break
        if not cap.isOpened():
            shared['running'] = False
            shared['cap'] = None
            return False
        shared['cap'] = cap
        shared['running'] = True
        shared['fixed_bbox'] = None

    # defaults
    box_w_des, box_h_des = shared.get('fixed_box_size', (300, 300))
    margin_right = shared.get('fixed_margin_right', 50)
    v_align = shared.get('fixed_v_align', 'center')

    def update_frame():
        if not shared.get('running'):
            return
        cap = shared.get('cap')
        if cap is None or not cap.isOpened():
            shared['running'] = False
            return

        ret, frame = cap.read()
        if not ret:
            label_widget.after(30, update_frame)
            return

        shared['frame'] = frame.copy()
        frame_h, frame_w = frame.shape[:2]

        # get label display size
        label_widget.update_idletasks()
        label_w = label_widget.winfo_width()
        label_h = label_widget.winfo_height()
        # fallback defaults if widget not yet rendered
        if label_w <= 1 or label_h <= 1:
            label_w, label_h = 640, 480

        # FIT mode: scale so frame fits inside label while keeping aspect ratio
        scale = min(label_w / frame_w, label_h / frame_h)
        disp_w = int(frame_w * scale)
        disp_h = int(frame_h * scale)

        # resize frame for display
        frame_disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        # compute letterbox padding (centered)
        pad_x = (label_w - disp_w) // 2
        pad_y = (label_h - disp_h) // 2

        # compute desired box size in display coords (if box bigger than disp, clamp)
        box_w = min(box_w_des, disp_w - 2)  # keep at least some margin
        box_h = min(box_h_des, disp_h - 2)

        # compute box top-left in display coords anchored to right with margin
        x_disp = pad_x + (disp_w - margin_right - box_w)
        # vertical alignment
        if v_align == 'top':
            y_disp = pad_y + 0
        elif v_align == 'bottom':
            y_disp = pad_y + (disp_h - box_h)
        else:  # center
            y_disp = pad_y + (disp_h - box_h) // 2

        # box coordinates relative to resized frame (frame_disp)
        x_in_frame = int(x_disp - pad_x)
        y_in_frame = int(y_disp - pad_y)
        x_in_frame = max(0, min(disp_w - 1, x_in_frame))
        y_in_frame = max(0, min(disp_h - 1, y_in_frame))
        x2_in_frame = max(0, min(disp_w, x_in_frame + box_w))
        y2_in_frame = max(0, min(disp_h, y_in_frame + box_h))

        # Draw the green fixed ROI box on frame_disp
        cv2.rectangle(frame_disp,
                      (x_in_frame, y_in_frame),
                      (x2_in_frame, y2_in_frame),
                      (0, 255, 0), 2)

        # convert display image back to RGB for Tkinter
        frame_rgb = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        label_widget.imgtk = imgtk
        label_widget.configure(image=imgtk)

        # compute corresponding bbox in ORIGINAL frame coordinates
        # (map the rectangle from resized frame back using 1/scale)
        x_orig = int((x_in_frame) / scale)
        y_orig = int((y_in_frame) / scale)
        w_orig = int((x2_in_frame - x_in_frame) / scale)
        h_orig = int((y2_in_frame - y_in_frame) / scale)

        # clamp bbox inside original frame
        x_orig = max(0, min(frame_w - 1, x_orig))
        y_orig = max(0, min(frame_h - 1, y_orig))
        w_orig = max(0, min(frame_w - x_orig, w_orig))
        h_orig = max(0, min(frame_h - y_orig, h_orig))

        shared['fixed_bbox'] = (x_orig, y_orig, w_orig, h_orig)

        # schedule next update
        label_widget.after(15, update_frame)

    label_widget.after(0, update_frame)
    return True

def stop_camera(shared, label_widget=None):
    shared['running'] = False
    cap = shared.get('cap')
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    shared['cap'] = None
    shared['frame'] = None
    shared['fixed_bbox'] = None
    if label_widget is not None:
        try:
            label_widget.config(image='')
            label_widget.imgtk = None
        except Exception:
            pass

