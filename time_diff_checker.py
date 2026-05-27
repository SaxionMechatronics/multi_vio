#!/usr/bin/env python3
"""
time_diff_checker.py — Time-difference estimator between an image topic and
an IMU topic in a ROS 2 bag.

Algorithm
---------
1.  User picks an image topic and an IMU topic from those present in the bag.
2.  User draws an ROI on the first frame; Lucas-Kanade optical flow tracks
    feature points inside the ROI throughout the video.
3.  Per-frame rotational speed around the camera Z-axis is estimated from the
    optical flow displacement field (curl / angular rate proxy):
        ω_cam[i] = Σ( (dx_j·y_j - dy_j·x_j) / r_j² ) / N
    where (dx, dy) is the displacement vector and (x, y) is the feature
    position relative to the frame centre; divided by the frame Δt to get
    rad/s.
4.  IMU angular-velocity Z component (or the axis that best correlates) is
    extracted and both signals are normalised (zero-mean, unit-std).
5.  Around each prominent motion peak (>1σ of the optical-flow signal) a 6σ
    time window is cut out and the two signals are cross-correlated to find
    the per-instance time lag.
6.  Results are displayed in a Tk dialog:
    •  Top: a permanent warning banner.
    •  Middle: per-instance tabbed plots (camera ω on top, IMU ω on bottom,
       both normalised; estimated lag annotated).
    •  Bottom: summary — average time difference across all instances.
"""

import io
import sys
import threading
from typing import Optional, List, Tuple, Dict

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    import cv2
except ImportError:
    cv2 = None  # checked at runtime before use

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
except ImportError:
    rosbag2_py = None

# ──────────────────────────────────────────────────────────────────────────────
# Colour palette (matches bag_checker.py)
# ──────────────────────────────────────────────────────────────────────────────
C = {
    'bg':         '#1e1e2e',
    'sidebar_bg': '#181825',
    'text':       '#cdd6f4',
    'text_dim':   '#7f849c',
    'accent':     '#89b4fa',
    'warn':       '#f38ba8',
    'ok':         '#a6e3a1',
    'grid':       '#313244',
    'cam':        '#89b4fa',   # camera signal colour
    'imu':        '#a6e3a1',   # imu signal colour
    'lag_line':   '#f9e2af',
}


# ──────────────────────────────────────────────────────────────────────────────
# Bag-reading helpers (image + IMU)
# ──────────────────────────────────────────────────────────────────────────────

def _storage_id_for(bag_path: str) -> str:
    if bag_path.endswith('.db3'):
        return 'sqlite3'
    if bag_path.endswith('.mcap'):
        return 'mcap'
    return ''


def _msg_stamp(msg) -> Optional[float]:
    if hasattr(msg, 'header') and hasattr(msg.header, 'stamp'):
        s = msg.header.stamp
        return s.sec + s.nanosec * 1e-9
    return None


def _is_image_type(type_str: str) -> bool:
    return type_str in (
        'sensor_msgs/msg/Image',
        'sensor_msgs/msg/CompressedImage',
    )


def _is_imu_type(type_str: str) -> bool:
    return type_str == 'sensor_msgs/msg/Imu'


def list_image_and_imu_topics(bag_path: str) -> Tuple[List[str], List[str]]:
    """Return (image_topics, imu_topics) found in the bag."""
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(
        uri=bag_path, storage_id=_storage_id_for(bag_path))
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    img_topics, imu_topics = [], []
    for info in reader.get_all_topics_and_types():
        if _is_image_type(info.type):
            img_topics.append(info.name)
        elif _is_imu_type(info.type):
            imu_topics.append(info.name)
    del reader
    return sorted(img_topics), sorted(imu_topics)


def _decode_image(msg, type_str: str) -> Optional[np.ndarray]:
    """Convert a ROS image message to a grayscale numpy uint8 array."""
    if cv2 is None:
        return None
    if type_str == 'sensor_msgs/msg/CompressedImage':
        buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return frame
    else:  # raw Image
        enc = msg.encoding.lower()
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if enc in ('bgr8', 'rgb8'):
            frame = arr.reshape((msg.height, msg.width, 3))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY if enc == 'bgr8'
                                  else cv2.COLOR_RGB2GRAY)
        elif enc == 'mono8':
            frame = arr.reshape((msg.height, msg.width))
        elif enc in ('bgra8', 'rgba8'):
            frame = arr.reshape((msg.height, msg.width, 4))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY if enc == 'bgra8'
                                  else cv2.COLOR_RGBA2GRAY)
        else:
            return None
        return frame


def read_image_and_imu(bag_path: str,
                        img_topic: str,
                        imu_topic: str,
                        progress_cb=None,
                        ) -> Tuple[List, List]:
    """
    Returns:
        frames : list of (stamp_s: float, gray_frame: np.ndarray)
        imu    : list of (stamp_s: float, wx: float, wy: float, wz: float)
    """
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(
        uri=bag_path, storage_id=_storage_id_for(bag_path))
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr')
    reader.open(storage_options, converter_options)

    topic_type_map = {i.name: i.type for i in reader.get_all_topics_and_types()}
    img_type = topic_type_map.get(img_topic, '')
    imu_cls = get_message('sensor_msgs/msg/Imu')
    try:
        img_cls = get_message(img_type)
    except Exception:
        img_cls = None

    frames: List[Tuple[float, np.ndarray]] = []
    imu_data: List[Tuple[float, float, float, float]] = []
    n = 0

    while reader.has_next():
        topic, data, recv_ns = reader.read_next()
        n += 1
        if progress_cb and n % 500 == 0:
            progress_cb(n)

        if topic == img_topic and img_cls is not None:
            try:
                msg = deserialize_message(data, img_cls)
                stamp = _msg_stamp(msg) or (recv_ns * 1e-9)
                frame = _decode_image(msg, img_type)
                if frame is not None:
                    frames.append((stamp, frame))
            except Exception:
                pass

        elif topic == imu_topic:
            try:
                msg = deserialize_message(data, imu_cls)
                stamp = _msg_stamp(msg) or (recv_ns * 1e-9)
                w = msg.angular_velocity
                imu_data.append((stamp, w.x, w.y, w.z))
            except Exception:
                pass

    del reader
    return frames, imu_data


# ──────────────────────────────────────────────────────────────────────────────
# Optical-flow Z-rotation estimator
# ──────────────────────────────────────────────────────────────────────────────

_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    if cv2 is not None else None,
)
_FEATURE_PARAMS = dict(maxCorners=200, qualityLevel=0.01, minDistance=7, blockSize=7)


def _roi_angular_rate(frames: List[Tuple[float, np.ndarray]],
                      roi: Tuple[int, int, int, int],
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate camera Z-rotation rate (rad/s proxy, normalised later) using
    Lucas-Kanade optical flow inside *roi* = (x0, y0, x1, y1).

    Returns (times, omega_z) — both 1-D numpy arrays of equal length.
    Omega is in the arbitrary units of (pixel-rad/s) — normalised downstream.
    """
    x0, y0, x1, y1 = roi
    times_out: List[float] = []
    omega_out: List[float] = []

    prev_gray = None
    prev_pts: Optional[np.ndarray] = None
    prev_t: Optional[float] = None

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    def _refresh_features(gray):
        mask = np.zeros_like(gray)
        mask[y0:y1, x0:x1] = 255
        pts = cv2.goodFeaturesToTrack(gray, mask=mask, **_FEATURE_PARAMS)
        return pts  # shape (N,1,2) or None

    for stamp, gray in frames:
        if prev_gray is None:
            prev_gray = gray
            prev_pts = _refresh_features(gray)
            prev_t = stamp
            continue

        dt = stamp - prev_t
        if dt <= 0 or prev_pts is None or len(prev_pts) == 0:
            prev_gray = gray
            prev_t = stamp
            prev_pts = _refresh_features(gray)
            continue

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, prev_pts, None, **_LK_PARAMS)

        if next_pts is None or status is None:
            prev_gray = gray
            prev_t = stamp
            prev_pts = _refresh_features(gray)
            continue

        good_prev = prev_pts[status[:, 0] == 1].reshape(-1, 2)
        good_next = next_pts[status[:, 0] == 1].reshape(-1, 2)

        if len(good_prev) < 4:
            prev_gray = gray
            prev_t = stamp
            prev_pts = _refresh_features(gray)
            continue

        # Displacement
        dx = good_next[:, 0] - good_prev[:, 0]
        dy = good_next[:, 1] - good_prev[:, 1]
        # Position relative to frame centre
        rx = good_prev[:, 0] - cx
        ry = good_prev[:, 1] - cy
        r2 = rx ** 2 + ry ** 2
        # Angular rate proxy: curl of displacement field (cross product)
        with np.errstate(divide='ignore', invalid='ignore'):
            curl = np.where(r2 > 1e-3, (dx * ry - dy * rx) / r2, 0.0)
        omega = np.mean(curl) / dt

        times_out.append((stamp + prev_t) / 2.0)  # mid-point time
        omega_out.append(omega)

        prev_gray = gray
        prev_t = stamp

        # Periodically refresh feature set to avoid drift
        if len(good_prev) < 20:
            prev_pts = _refresh_features(gray)
        else:
            prev_pts = good_next.reshape(-1, 1, 2)

    return np.array(times_out), np.array(omega_out)


# ──────────────────────────────────────────────────────────────────────────────
# Signal processing helpers
# ──────────────────────────────────────────────────────────────────────────────

def _normalise(sig: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std normalisation. Returns copy."""
    s = sig - np.mean(sig)
    std = np.std(s)
    if std < 1e-12:
        return s
    return s / std


def _find_peaks(sig: np.ndarray, threshold_sigma: float = 1.0) -> np.ndarray:
    """Return indices of local maxima of |sig| that exceed threshold_sigma*std.

    Pure-numpy implementation — no scipy required.
    """
    abs_sig = np.abs(sig)
    thresh = threshold_sigma * np.std(abs_sig)
    min_dist = max(5, len(sig) // 20)

    # A point is a local maximum if it is greater than its immediate neighbours
    n = len(abs_sig)
    candidates = np.where(
        (abs_sig[1:-1] >= abs_sig[:-2]) &
        (abs_sig[1:-1] >= abs_sig[2:]) &
        (abs_sig[1:-1] >= thresh)
    )[0] + 1  # offset back to original indices

    if len(candidates) == 0:
        return candidates

    # Enforce minimum distance: keep the highest peak in each neighbourhood
    selected = []
    last_kept = -min_dist - 1
    # Sort by descending height so the tallest peak wins in each neighbourhood
    order = candidates[np.argsort(abs_sig[candidates])[::-1]]
    mask = np.zeros(n, dtype=bool)
    for idx in order:
        if not any(mask[max(0, idx - min_dist):idx + min_dist + 1]):
            mask[idx] = True
    peaks = np.sort(np.where(mask)[0])
    return peaks


def _cross_correlate_lag(sig_ref: np.ndarray, sig_query: np.ndarray,
                          dt: float, max_lag_s: float = 2.0) -> float:
    """
    Return lag (seconds) between sig_ref (camera) and sig_query (IMU).

    Uses numpy.correlate (unambiguous lag mapping) restricted to ±max_lag_s.

    Sign convention (verified with a synthetic shifted pair):
      Positive lag → IMU leads  (IMU event timestamp is earlier, i.e. t_imu < t_cam)
      Negative lag → camera leads (camera event timestamp is earlier)

    t_imu_peak = t_cam_peak − lag
    """
    xcorr = np.correlate(sig_ref, sig_query, mode='full')
    # numpy.correlate(a,b,'full')[k]  corresponds to lag = k − (len(b)−1)
    n_q = len(sig_query)
    n_r = len(sig_ref)
    lags = np.arange(-(n_q - 1), n_r)   # length n_r + n_q − 1
    norm = np.linalg.norm(sig_ref) * np.linalg.norm(sig_query)
    if norm > 0:
        xcorr = xcorr / norm
    max_lag_samples = max(1, int(round(max_lag_s / dt)))
    valid = np.abs(lags) <= max_lag_samples
    xcorr_masked = np.where(valid, xcorr, -np.inf)
    best = int(np.argmax(xcorr_masked))
    return float(lags[best]) * dt


def _best_imu_axis(cam_norm: np.ndarray, cam_times: np.ndarray,
                   imu_norm_axes: List[np.ndarray], imu_times: np.ndarray
                   ) -> Tuple[int, np.ndarray]:
    """
    Pick the IMU axis (0=x,1=y,2=z) whose interpolated signal has the
    highest absolute Pearson correlation with the camera signal.
    Returns (axis_index, interpolated_imu_signal_on_cam_times).
    """
    best_corr = -1.0
    best_axis = 2  # default to Z
    best_interp = None
    for idx, imu_ax in enumerate(imu_norm_axes):
        interp = np.interp(cam_times, imu_times, imu_ax)
        c = float(np.abs(np.corrcoef(cam_norm, interp)[0, 1]))
        if c > best_corr:
            best_corr = c
            best_axis = idx
            best_interp = interp
    return best_axis, best_interp


# ──────────────────────────────────────────────────────────────────────────────
# ROI picker (blocking Tk window)
# ──────────────────────────────────────────────────────────────────────────────

class _ROIPicker:
    """Show the first frame in a Tk canvas; user draws a rectangle."""

    def __init__(self, parent, frame: np.ndarray):
        self.roi: Optional[Tuple[int, int, int, int]] = None
        self._win = tk.Toplevel(parent)
        self._win.title('Draw ROI — click and drag, then close')
        self._win.configure(bg=C['bg'])
        self._win.grab_set()

        h, w = frame.shape[:2]
        # Scale down if too large
        max_dim = 700
        scale = min(max_dim / w, max_dim / h, 1.0)
        disp_w = int(w * scale)
        disp_h = int(h * scale)
        self._scale = scale

        # Convert gray to PhotoImage via PIL or manual
        try:
            from PIL import Image as PILImage, ImageTk
            pil = PILImage.fromarray(frame).resize((disp_w, disp_h))
            self._photo = ImageTk.PhotoImage(pil)
        except ImportError:
            # Fallback: write PPM in memory and load with Tk
            import struct
            rgb = np.stack([frame, frame, frame], axis=-1)
            if scale != 1.0:
                import cv2 as _cv2
                rgb = _cv2.resize(rgb, (disp_w, disp_h))
            header = f'P6\n{disp_w} {disp_h}\n255\n'.encode()
            data = header + rgb.tobytes()
            self._photo = tk.PhotoImage(data=data)

        tk.Label(self._win, text='Click and drag to select ROI, then close this window.',
                 bg=C['bg'], fg=C['text'], font=('Helvetica', 9)).pack(pady=(6, 2))

        self._canvas = tk.Canvas(self._win, width=disp_w, height=disp_h,
                                  bg=C['bg'], highlightthickness=0, cursor='crosshair')
        self._canvas.pack(padx=8, pady=8)
        self._canvas.create_image(0, 0, anchor='nw', image=self._photo)

        self._rect_id = None
        self._x0 = self._y0 = 0

        self._canvas.bind('<ButtonPress-1>', self._on_press)
        self._canvas.bind('<B1-Motion>', self._on_drag)
        self._canvas.bind('<ButtonRelease-1>', self._on_release)

        tk.Button(self._win, text='Confirm ROI', bg=C['accent'], fg=C['bg'],
                  font=('Helvetica', 9, 'bold'),
                  command=self._confirm).pack(pady=(0, 8))

        self._win.protocol('WM_DELETE_WINDOW', self._confirm)

    def _on_press(self, e):
        self._x0, self._y0 = e.x, e.y
        if self._rect_id:
            self._canvas.delete(self._rect_id)

    def _on_drag(self, e):
        if self._rect_id:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(
            self._x0, self._y0, e.x, e.y,
            outline=C['accent'], width=2)

    def _on_release(self, e):
        x1, y1 = e.x, e.y
        s = self._scale
        x0s = int(min(self._x0, x1) / s)
        y0s = int(min(self._y0, y1) / s)
        x1s = int(max(self._x0, x1) / s)
        y1s = int(max(self._y0, y1) / s)
        if x1s > x0s and y1s > y0s:
            self.roi = (x0s, y0s, x1s, y1s)

    def _confirm(self):
        self._win.grab_release()
        self._win.destroy()


# ──────────────────────────────────────────────────────────────────────────────
# Main dialog
# ──────────────────────────────────────────────────────────────────────────────

class TimeDiffCheckerDialog:
    """
    Modal-style Toplevel dialog that runs the full time-difference pipeline.
    Called from bag_checker.py with the bag path and pre-loaded topic list.
    """

    def __init__(self, parent: tk.Tk, bag_path: str, all_stats: dict):
        self._parent = parent
        self._bag_path = bag_path
        self._all_stats = all_stats  # from bag_checker — used only for topic listing

        self._win = tk.Toplevel(parent)
        self._win.title('Time Difference Check')
        self._win.configure(bg=C['bg'])
        self._win.geometry('900x680')
        self._win.minsize(750, 500)
        self._win.grab_set()

        self._build_ui()

    # ── UI: static warning + topic selectors ─────────────────────────────────

    def _build_ui(self):
        # ── Permanent warning banner (always on top) ──────────────────────
        warn_frame = tk.Frame(self._win, bg='#45475a', bd=0)
        warn_frame.pack(fill=tk.X, padx=0, pady=0)

        tk.Label(
            warn_frame,
            text='⚠  WARNING',
            bg='#45475a', fg=C['warn'],
            font=('Helvetica', 10, 'bold'),
            anchor='w', padx=14, pady=6,
        ).pack(fill=tk.X)

        tk.Label(
            warn_frame,
            text=(
                'This tool requires a ROS 2 bag that contains:\n'
                '  •  An image topic  (sensor_msgs/msg/Image  or  sensor_msgs/msg/CompressedImage)\n'
                '  •  An IMU topic    (sensor_msgs/msg/Imu)\n\n'
                'The experiment must include relatively sudden rotations around the camera\'s\n'
                'optical (Z) axis so that the motion is visible both in the images and the IMU.\n'
                'Without such rotational excitation the time-difference estimate will be unreliable.'
            ),
            bg='#45475a', fg=C['text'],
            font=('Helvetica', 9),
            justify=tk.LEFT, anchor='w', padx=24,
        ).pack(fill=tk.X, pady=(0, 10))

        ttk.Separator(self._win, orient='horizontal').pack(fill=tk.X)

        # ── Topic selectors ───────────────────────────────────────────────
        sel_frame = tk.Frame(self._win, bg=C['bg'])
        sel_frame.pack(fill=tk.X, padx=16, pady=10)

        # Discover topics from the bag
        if rosbag2_py is None:
            messagebox.showerror('Error', 'rosbag2_py not available.', parent=self._win)
            self._win.destroy()
            return

        try:
            img_topics, imu_topics = list_image_and_imu_topics(self._bag_path)
        except Exception as exc:
            messagebox.showerror('Error', f'Could not list bag topics:\n{exc}',
                                 parent=self._win)
            self._win.destroy()
            return

        if not img_topics:
            messagebox.showerror('No image topics',
                                 'No sensor_msgs/msg/Image or CompressedImage topics found.',
                                 parent=self._win)
            self._win.destroy()
            return

        if not imu_topics:
            messagebox.showerror('No IMU topics',
                                 'No sensor_msgs/msg/Imu topics found.',
                                 parent=self._win)
            self._win.destroy()
            return

        # Image topic selector
        tk.Label(sel_frame, text='Image topic:', bg=C['bg'], fg=C['text'],
                 font=('Helvetica', 9, 'bold')).grid(row=0, column=0, sticky='w', pady=4)
        self._img_var = tk.StringVar(value=img_topics[0])
        img_cb = ttk.Combobox(sel_frame, textvariable=self._img_var,
                               values=img_topics, state='readonly', width=55)
        img_cb.grid(row=0, column=1, padx=12, pady=4, sticky='w')

        # IMU topic selector
        tk.Label(sel_frame, text='IMU topic:', bg=C['bg'], fg=C['text'],
                 font=('Helvetica', 9, 'bold')).grid(row=1, column=0, sticky='w', pady=4)
        self._imu_var = tk.StringVar(value=imu_topics[0])
        imu_cb = ttk.Combobox(sel_frame, textvariable=self._imu_var,
                               values=imu_topics, state='readonly', width=55)
        imu_cb.grid(row=1, column=1, padx=12, pady=4, sticky='w')

        ttk.Separator(self._win, orient='horizontal').pack(fill=tk.X, padx=4)

        # ── Action button ─────────────────────────────────────────────────
        btn_frame = tk.Frame(self._win, bg=C['bg'])
        btn_frame.pack(fill=tk.X, padx=16, pady=8)

        self._run_btn = tk.Button(
            btn_frame,
            text='Load topics and pick ROI',
            bg=C['accent'], fg=C['bg'],
            font=('Helvetica', 10, 'bold'),
            relief=tk.FLAT, padx=16, pady=6,
            command=self._on_run,
        )
        self._run_btn.pack(side=tk.LEFT)

        self._status_var = tk.StringVar(value='')
        tk.Label(btn_frame, textvariable=self._status_var,
                 bg=C['bg'], fg=C['text_dim'],
                 font=('Monospace', 8)).pack(side=tk.LEFT, padx=16)

        ttk.Separator(self._win, orient='horizontal').pack(fill=tk.X, padx=4)

        # ── Results area (populated after analysis) ───────────────────────
        self._results_frame = tk.Frame(self._win, bg=C['bg'])
        self._results_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _on_run(self):
        if cv2 is None:
            messagebox.showerror('Error', 'opencv-python (cv2) is required.',
                                 parent=self._win)
            return

        self._run_btn.config(state=tk.DISABLED)
        self._status_var.set('Reading bag…')
        self._win.update()

        img_topic = self._img_var.get()
        imu_topic = self._imu_var.get()

        def _progress(n):
            self._status_var.set(f'Reading bag… {n} msgs')
            self._win.update_idletasks()

        try:
            frames, imu_data = read_image_and_imu(
                self._bag_path, img_topic, imu_topic, progress_cb=_progress)
        except Exception as exc:
            messagebox.showerror('Error', f'Failed to read bag:\n{exc}', parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        if len(frames) < 10:
            messagebox.showerror('Error',
                                 f'Only {len(frames)} frames decoded — cannot proceed.',
                                 parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        if len(imu_data) < 10:
            messagebox.showerror('Error',
                                 f'Only {len(imu_data)} IMU samples — cannot proceed.',
                                 parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        self._status_var.set(f'{len(frames)} frames, {len(imu_data)} IMU samples loaded. Draw ROI…')
        self._win.update()

        # ── ROI picker ────────────────────────────────────────────────────
        picker = _ROIPicker(self._win, frames[0][1])
        self._win.wait_window(picker._win)

        roi = picker.roi
        if roi is None:
            # Fallback: centre half of the frame
            h, w = frames[0][1].shape[:2]
            roi = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
            self._status_var.set('No ROI drawn — using centre half of frame.')
        else:
            self._status_var.set(f'ROI: {roi}. Computing optical flow…')
        self._win.update()

        # ── Optical flow ──────────────────────────────────────────────────
        try:
            cam_times, cam_omega = _roi_angular_rate(frames, roi)
        except Exception as exc:
            messagebox.showerror('Error', f'Optical flow failed:\n{exc}', parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        if len(cam_omega) < 5:
            messagebox.showerror('Error', 'Could not compute camera motion — too few features tracked.',
                                 parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        # ── IMU arrays ────────────────────────────────────────────────────
        imu_arr = np.array(imu_data, dtype=np.float64)
        imu_times = imu_arr[:, 0]
        imu_wx    = imu_arr[:, 1]
        imu_wy    = imu_arr[:, 2]
        imu_wz    = imu_arr[:, 3]

        # ── Normalise all signals ─────────────────────────────────────────
        cam_norm    = _normalise(cam_omega)
        imu_wx_norm = _normalise(imu_wx)
        imu_wy_norm = _normalise(imu_wy)
        imu_wz_norm = _normalise(imu_wz)

        # ── Find best IMU axis ────────────────────────────────────────────
        best_axis, imu_interp = _best_imu_axis(
            cam_norm, cam_times,
            [imu_wx_norm, imu_wy_norm, imu_wz_norm], imu_times)
        axis_name = ['X', 'Y', 'Z'][best_axis]
        imu_norm_full = [imu_wx_norm, imu_wy_norm, imu_wz_norm][best_axis]

        # ── Detect motion peaks ───────────────────────────────────────────
        try:
            peak_indices = _find_peaks(cam_norm, threshold_sigma=1.0)
        except Exception as exc:
            messagebox.showerror('Error', f'Peak detection failed:\n{exc}', parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('')
            return

        if len(peak_indices) == 0:
            messagebox.showwarning('No motion peaks',
                                   'No significant motion peaks detected in the camera signal.\n'
                                   'Ensure the bag contains sudden rotations.',
                                   parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('No peaks found.')
            return

        # ── Per-peak analysis ─────────────────────────────────────────────
        self._status_var.set(f'Analysing {len(peak_indices)} motion peak(s)…')
        self._win.update()

        instances = []  # list of dicts, one per peak
        dt_cam = float(np.median(np.diff(cam_times))) if len(cam_times) > 1 else 1.0 / 30
        abs_cam = np.abs(cam_norm)

        for pi, peak_idx in enumerate(peak_indices):
            peak_t = cam_times[peak_idx]
            peak_val = abs_cam[peak_idx]

            # ── Estimate local peak half-width (FWHM/2) ───────────────────
            # Walk left/right from the peak until the signal drops to half-max
            half_max_val = peak_val * 0.5
            left = peak_idx
            while left > 0 and abs_cam[left] >= half_max_val:
                left -= 1
            right = peak_idx
            while right < len(abs_cam) - 1 and abs_cam[right] >= half_max_val:
                right += 1
            # fwhm_s = full-width-half-max in seconds; floor at 3 frames
            fwhm_s = max(cam_times[right] - cam_times[left], 3.0 * dt_cam)

            # 6σ window where σ ≈ FWHM/2.355 (Gaussian approximation)
            # Simplification: half_win = 3 × FWHM (generous but local)
            half_win = max(3.0 * fwhm_s, 0.5)
            t_lo = peak_t - half_win
            t_hi = peak_t + half_win

            # Camera slice
            cam_mask = (cam_times >= t_lo) & (cam_times <= t_hi)
            if np.sum(cam_mask) < 5:
                continue
            c_t = cam_times[cam_mask]
            c_sig = cam_norm[cam_mask]

            # IMU slice — extra 1 s on each side so the cross-correlation
            # can find lags up to 1 s without running out of IMU data
            extra = 1.0
            imu_mask = (imu_times >= t_lo - extra) & (imu_times <= t_hi + extra)
            if np.sum(imu_mask) < 5:
                continue
            i_t = imu_times[imu_mask]
            i_sig = imu_norm_full[imu_mask]

            # Resample IMU onto camera time grid for cross-correlation
            imu_on_cam = np.interp(c_t, i_t, i_sig)

            # Cross-correlation lag limited to ±half_win (local search only)
            lag_s = _cross_correlate_lag(c_sig, imu_on_cam, dt_cam,
                                         max_lag_s=half_win)
            lag_ms = lag_s * 1e3

            instances.append({
                'peak_idx': peak_idx,
                'peak_t':   peak_t,
                'cam_t':    c_t,
                'cam_sig':  c_sig,
                'imu_t':    i_t,
                'imu_sig':  i_sig,
                'imu_on_cam': imu_on_cam,
                'lag_ms':   lag_ms,
                'axis':     axis_name,
            })

        if not instances:
            messagebox.showwarning('No instances',
                                   'No motion instances with enough data could be extracted.',
                                   parent=self._win)
            self._run_btn.config(state=tk.NORMAL)
            self._status_var.set('No usable instances.')
            return

        avg_lag = float(np.mean([inst['lag_ms'] for inst in instances]))

        self._status_var.set(
            f'Done — {len(instances)} instance(s) | best IMU axis: {axis_name} | '
            f'avg lag = {avg_lag:+.1f} ms'
        )
        self._run_btn.config(state=tk.NORMAL)

        self._show_results(instances, imu_times, imu_wx_norm, imu_wy_norm, imu_wz_norm,
                           cam_times, cam_norm, avg_lag, axis_name)

    # ── Results visualisation ─────────────────────────────────────────────────

    def _show_results(self,
                      instances: list,
                      imu_times: np.ndarray,
                      imu_wx: np.ndarray, imu_wy: np.ndarray, imu_wz: np.ndarray,
                      cam_times: np.ndarray, cam_norm: np.ndarray,
                      avg_lag: float, best_axis: str):

        # Clear previous results
        for w in self._results_frame.winfo_children():
            w.destroy()

        # ── IMU overview plot ─────────────────────────────────────────────
        overview_frame = tk.Frame(self._results_frame, bg=C['bg'])
        overview_frame.pack(fill=tk.X, padx=4, pady=(4, 0))

        tk.Label(overview_frame, text='IMU Angular Velocities (normalised)',
                 bg=C['bg'], fg=C['accent'],
                 font=('Helvetica', 9, 'bold')).pack(anchor='w', padx=8)

        fig_ov = Figure(figsize=(8, 1.8), facecolor=C['bg'])
        ax_ov = fig_ov.add_subplot(111)
        _style_ax(ax_ov)
        t0 = imu_times[0]
        ax_ov.plot(imu_times - t0, imu_wx, color='#cba6f7', lw=0.8, label='ωx')
        ax_ov.plot(imu_times - t0, imu_wy, color='#fab387', lw=0.8, label='ωy')
        ax_ov.plot(imu_times - t0, imu_wz, color=C['imu'],  lw=0.8, label='ωz')
        ax_ov.set_xlabel('Time (s)', color=C['text'], fontsize=7)
        ax_ov.set_ylabel('Norm. ω', color=C['text'], fontsize=7)
        leg = ax_ov.legend(fontsize=7, facecolor='#313244',
                            edgecolor=C['grid'], labelcolor=C['text'],
                            loc='upper right', ncol=3)
        fig_ov.tight_layout(pad=0.5)

        cv_ov = FigureCanvasTkAgg(fig_ov, master=overview_frame)
        cv_ov.get_tk_widget().pack(fill=tk.X, padx=4, pady=2)
        cv_ov.draw()

        ttk.Separator(self._results_frame, orient='horizontal').pack(fill=tk.X, padx=4, pady=4)

        # ── Per-instance tabs ─────────────────────────────────────────────
        tab_label = tk.Label(
            self._results_frame,
            text=f'Motion Instances  ({len(instances)} found)  |  '
                 f'Best IMU axis: ω{best_axis}  |  '
                 f'Average time difference: {avg_lag:+.1f} ms  '
                 f'({"IMU leads" if avg_lag > 0 else "camera leads"} by {abs(avg_lag):.1f} ms)',
            bg=C['bg'], fg=C['ok'],
            font=('Helvetica', 9, 'bold'),
        )
        tab_label.pack(anchor='w', padx=12, pady=(0, 4))

        notebook = ttk.Notebook(self._results_frame)
        notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

        style = ttk.Style()
        style.configure('TNotebook', background=C['bg'], borderwidth=0)
        style.configure('TNotebook.Tab', background=C['sidebar_bg'],
                         foreground=C['text'], padding=[8, 3])
        style.map('TNotebook.Tab',
                   background=[('selected', C['grid'])],
                   foreground=[('selected', C['accent'])])

        t0_global = cam_times[0]

        for idx, inst in enumerate(instances):
            tab = tk.Frame(notebook, bg=C['bg'])
            notebook.add(tab, text=f'Instance {idx + 1}  ({inst["lag_ms"]:+.0f} ms)')

            fig = Figure(figsize=(7, 3.5), facecolor=C['bg'])
            ax_cam = fig.add_subplot(211)
            ax_imu = fig.add_subplot(212, sharex=ax_cam)

            _style_ax(ax_cam)
            _style_ax(ax_imu)

            c_t_rel = inst['cam_t'] - t0_global
            i_t_rel = inst['imu_t'] - t0_global
            peak_t_rel = inst['peak_t'] - t0_global

            # Camera subplot
            ax_cam.plot(c_t_rel, inst['cam_sig'], color=C['cam'], lw=1.2,
                        label='Camera ω_z (norm.)')
            ax_cam.axvline(peak_t_rel, color=C['lag_line'], lw=0.8, ls='--', alpha=0.7)
            ax_cam.set_ylabel('Camera\n(norm.)', color=C['text'], fontsize=7)
            ax_cam.legend(fontsize=7, facecolor='#313244', edgecolor=C['grid'],
                           labelcolor=C['text'], loc='upper right')
            ax_cam.set_title(
                f'Instance {idx + 1}  — peak @ t={peak_t_rel:.2f} s   '
                f'estimated lag = {inst["lag_ms"]:+.1f} ms  '
                f'({"IMU leads" if inst["lag_ms"] > 0 else "camera leads"})',
                color=C['text'], fontsize=8, pad=4,
            )

            # IMU subplot — show raw IMU signal over the wider window,
            # then the resampled version on the camera grid (used for xcorr)
            ax_imu.plot(i_t_rel, inst['imu_sig'], color=C['imu'], lw=0.9,
                        alpha=0.45, label=f'IMU ω{inst["axis"]} (norm., raw rate)')
            ax_imu.plot(c_t_rel, inst['imu_on_cam'], color=C['imu'], lw=1.4,
                        label=f'IMU ω{inst["axis"]} (resampled to cam grid)')

            # Vertical markers: camera peak (dashed) and IMU peak (dotted),
            # separated by the estimated lag
            ax_imu.axvline(peak_t_rel, color=C['lag_line'], lw=1.0,
                            ls='--', alpha=0.8, label=f'Camera peak (t={peak_t_rel:.2f} s)')
            imu_peak_t_rel = peak_t_rel - inst['lag_ms'] / 1e3
            ax_imu.axvline(imu_peak_t_rel, color=C['warn'], lw=1.0,
                            ls='--', alpha=0.8,
                            label=f'IMU peak (lag = {inst["lag_ms"]:+.1f} ms)')

            ax_imu.set_xlabel('Time since bag start (s)', color=C['text'], fontsize=7)
            ax_imu.set_ylabel(f'IMU ω{inst["axis"]}\n(norm.)', color=C['text'], fontsize=7)
            ax_imu.legend(fontsize=7, facecolor='#313244', edgecolor=C['grid'],
                           labelcolor=C['text'], loc='upper right')

            fig.tight_layout(pad=0.8)

            canvas = FigureCanvasTkAgg(fig, master=tab)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            canvas.draw()

        # ── Summary label ─────────────────────────────────────────────────
        lags = [inst['lag_ms'] for inst in instances]
        summary = (
            f'Instances: {len(instances)}   |   '
            f'Lags (ms): {", ".join(f"{l:+.1f}" for l in lags)}   |   '
            f'Mean: {avg_lag:+.1f} ms   Std: {float(np.std(lags)):.1f} ms   |   '
            f'Best IMU axis: ω{best_axis}'
        )
        tk.Label(self._results_frame, text=summary,
                 bg=C['sidebar_bg'], fg=C['text_dim'],
                 font=('Monospace', 8),
                 anchor='w', padx=12, pady=5,
                 relief=tk.FLAT, bd=0
                 ).pack(fill=tk.X, side=tk.BOTTOM)


# ──────────────────────────────────────────────────────────────────────────────
# Matplotlib axes styling helper (mirrors bag_checker.py colour palette)
# ──────────────────────────────────────────────────────────────────────────────

def _style_ax(ax):
    ax.set_facecolor(C['bg'])
    ax.tick_params(colors=C['text'], labelsize=7)
    ax.xaxis.label.set_color(C['text'])
    ax.yaxis.label.set_color(C['text'])
    ax.title.set_color(C['text'])
    for spine in ax.spines.values():
        spine.set_color(C['grid'])
    ax.grid(True, color=C['grid'], linestyle='--', linewidth=0.4, zorder=0)
