#!/usr/bin/env python3
"""
bag_checker.py — Standalone ROS2 bag sanity-check tool.

Usage:
    python3 bag_checker.py /path/to/my_bag

Left panel  : all topics listed as radio buttons with average frequency.
              Topics whose timestamps do not share the same time reference as
              the majority are highlighted in red.
Right panel : scatter plot of Δt between consecutive messages (in ms) over
              time, using header.stamp when available, otherwise bag receipt
              time.  Mean Δt is drawn as a dashed horizontal line; ±1σ band
              is shaded.  Stats bar above the plot shows msg count, avg freq,
              mean Δt, and σ(Δt).

Requirements (all available on a standard ROS 2 Humble install):
    rosbag2_py, rclpy, rosidl_runtime_py, numpy, matplotlib, tkinter
"""

import sys
import os
import argparse
from typing import Optional

import numpy as np
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
except ImportError as exc:
    sys.exit(
        f'[ERROR] Missing ROS 2 Python packages: {exc}\n'
        'Source your ROS 2 workspace before running this script.\n'
        '  source /opt/ros/humble/setup.bash'
    )


# ─── Bag reading ──────────────────────────────────────────────────────────────

def _storage_id_for(bag_path: str) -> str:
    """Infer rosbag2 storage plugin from path."""
    if bag_path.endswith('.db3'):
        return 'sqlite3'
    if bag_path.endswith('.mcap'):
        return 'mcap'
    return ''          # let rosbag2 auto-detect from metadata.yaml


def _extract_stamp(msg) -> Optional[float]:
    """Return float seconds from the first stamp found in a message, or None."""
    # Standard std_msgs/Header
    if hasattr(msg, 'header') and hasattr(msg.header, 'stamp'):
        s = msg.header.stamp
        return s.sec + s.nanosec * 1e-9
    # tf2_msgs/TFMessage
    if hasattr(msg, 'transforms') and len(msg.transforms) > 0:
        s = msg.transforms[0].header.stamp
        return s.sec + s.nanosec * 1e-9
    return None


def read_bag(bag_path: str) -> dict:
    """
    Read every message from the bag and return per-topic data.

    Returns dict: topic_name -> {
        'type'          : str,
        'header_stamps' : np.ndarray[float64],   # from msg.header.stamp
        'bag_stamps'    : np.ndarray[float64],   # from bag receipt time
        'has_header'    : bool,
    }
    """
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(
        uri=bag_path,
        storage_id=_storage_id_for(bag_path),
    )
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr',
    )
    reader.open(storage_options, converter_options)

    topic_type_map = {
        info.name: info.type
        for info in reader.get_all_topics_and_types()
    }

    # Pre-load Python message classes (skip unknown types gracefully)
    msg_classes: dict = {}
    for topic, type_str in topic_type_map.items():
        try:
            msg_classes[topic] = get_message(type_str)
        except Exception:
            msg_classes[topic] = None

    raw: dict = {
        t: {'type': tp, 'header_stamps': [], 'bag_stamps': [], 'has_header': False}
        for t, tp in topic_type_map.items()
    }

    n_total = 0
    while reader.has_next():
        topic, data, recv_ns = reader.read_next()
        n_total += 1
        if n_total % 5000 == 0:
            print(f'  … {n_total} messages read', end='\r', flush=True)

        raw[topic]['bag_stamps'].append(recv_ns * 1e-9)

        cls = msg_classes.get(topic)
        if cls is None:
            continue
        try:
            msg = deserialize_message(data, cls)
            stamp = _extract_stamp(msg)
            if stamp is not None:
                raw[topic]['header_stamps'].append(stamp)
                raw[topic]['has_header'] = True
        except Exception:
            pass

    print(f'  … {n_total} messages read — done.         ')

    result = {}
    for topic, d in raw.items():
        result[topic] = {
            'type':          d['type'],
            'bag_stamps':    np.asarray(d['bag_stamps'],    dtype=np.float64),
            'header_stamps': np.asarray(d['header_stamps'], dtype=np.float64),
            'has_header':    d['has_header'],
        }
    del reader
    return result


# ─── Statistics ───────────────────────────────────────────────────────────────

def compute_stats(topic_data: dict) -> dict:
    """
    Compute timing statistics for each topic and detect time-reference outliers.

    A topic is flagged as a time-reference outlier when its median timestamp
    differs from the global median of all topics by more than 1e5 seconds
    (≈ 27 hours) — which reliably separates wall-clock topics from topics
    stamped at simulation time starting near zero, or sensors with mismatched
    epoch offsets.
    """
    stats: dict = {}

    for topic, d in topic_data.items():
        # Prefer header stamps when they exist
        stamps = (
            d['header_stamps']
            if d['has_header'] and len(d['header_stamps']) > 1
            else d['bag_stamps']
        )

        if len(stamps) < 2:
            stats[topic] = {
                'has_header': d['has_header'],
                'type': d['type'],
                'stamps': stamps,
                'diffs': np.array([], dtype=np.float64),
                'avg_freq': 0.0,
                'avg_diff': float('nan'),
                'std_diff': float('nan'),
            }
            continue

        stamps_sorted = np.sort(stamps)
        diffs = np.diff(stamps_sorted)
        diffs = diffs[diffs > 0]   # drop zero/negative (TF message batches, etc.)

        if len(diffs) == 0:
            avg_freq = 0.0
            avg_diff = float('nan')
            std_diff = float('nan')
        else:
            avg_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs))
            duration = stamps_sorted[-1] - stamps_sorted[0]
            avg_freq = (len(stamps) - 1) / duration if duration > 0 else 0.0

        stats[topic] = {
            'has_header': d['has_header'],
            'type': d['type'],
            'stamps': stamps,
            'bag_stamps': d['bag_stamps'],
            'diffs': diffs,
            'avg_freq': avg_freq,
            'avg_diff': avg_diff,
            'std_diff': std_diff,
        }

    # ── Time-reference outlier detection ─────────────────────────────────────
    topic_medians = {
        t: float(np.median(s['stamps']))
        for t, s in stats.items()
        if len(s['stamps']) > 0
    }

    if topic_medians:
        global_median = float(np.median(list(topic_medians.values())))
        for topic in stats:
            m = topic_medians.get(topic)
            stats[topic]['time_ref_outlier'] = (
                m is not None and abs(m - global_median) > 1e5
            )
    else:
        for topic in stats:
            stats[topic]['time_ref_outlier'] = False

    return stats


# ─── UI ───────────────────────────────────────────────────────────────────────

# Catppuccin-Mocha palette (readable dark theme)
C = {
    'bg':         '#1e1e2e',
    'sidebar_bg': '#181825',
    'text':       '#cdd6f4',
    'text_dim':   '#7f849c',
    'accent':     '#89b4fa',
    'warn':       '#f38ba8',
    'ok':         '#a6e3a1',
    'grid':       '#313244',
    'line':       '#89b4fa',
    'avg_line':   '#f9e2af',
}


class BagCheckerApp:

    def __init__(self, root: tk.Tk, stats: dict, bag_path: str = ''):
        self.root = root
        self.stats = stats
        self.bag_path = bag_path
        self.selected_topic = tk.StringVar()
        self._build_ui()

        topics = sorted(stats.keys())
        if topics:
            self.selected_topic.set(topics[0])
            self._on_topic_select()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.title('ROS2 Bag Sanity Checker')
        self.root.configure(bg=C['bg'])
        self.root.geometry('1300x720')
        self.root.minsize(900, 500)

        # ── Top toolbar ───────────────────────────────────────────────────
        toolbar = tk.Frame(self.root, bg=C['sidebar_bg'], pady=4)
        toolbar.pack(fill=tk.X, padx=0, pady=0)

        tk.Button(
            toolbar,
            text='⏱  Time Difference Check',
            bg='#313244', fg=C['accent'],
            font=('Helvetica', 9, 'bold'),
            relief=tk.FLAT, padx=12, pady=4,
            activebackground=C['grid'],
            activeforeground=C['accent'],
            command=self._open_time_diff_checker,
        ).pack(side=tk.LEFT, padx=8)

        paned = tk.PanedWindow(
            self.root, orient=tk.HORIZONTAL,
            bg=C['bg'], sashwidth=6, sashrelief=tk.FLAT,
        )
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ── Left sidebar ──────────────────────────────────────────────────
        sidebar = tk.Frame(paned, bg=C['sidebar_bg'], width=340)
        sidebar.pack_propagate(False)
        paned.add(sidebar, minsize=200)

        tk.Label(
            sidebar, text='Topics', bg=C['sidebar_bg'], fg=C['accent'],
            font=('Helvetica', 11, 'bold'), anchor='w', padx=10, pady=7,
        ).pack(fill=tk.X)

        tk.Label(
            sidebar,
            text='[red = different time reference]',
            bg=C['sidebar_bg'], fg=C['warn'],
            font=('Helvetica', 8), anchor='w', padx=10, pady=0,
        ).pack(fill=tk.X)

        ttk.Separator(sidebar, orient='horizontal').pack(fill=tk.X, padx=4, pady=4)

        # Scrollable canvas
        scroll_canvas = tk.Canvas(sidebar, bg=C['sidebar_bg'], highlightthickness=0)
        vbar = ttk.Scrollbar(sidebar, orient='vertical', command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._radio_frame = tk.Frame(scroll_canvas, bg=C['sidebar_bg'])
        win_id = scroll_canvas.create_window((0, 0), window=self._radio_frame, anchor='nw')

        self._radio_frame.bind(
            '<Configure>',
            lambda e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox('all')),
        )
        scroll_canvas.bind(
            '<Configure>',
            lambda e: scroll_canvas.itemconfig(win_id, width=e.width),
        )

        # Mouse-wheel scrolling (Linux uses Button-4/5)
        for seq, delta in (('<Button-4>', -1), ('<Button-5>', 1)):
            scroll_canvas.bind_all(
                seq, lambda e, d=delta: scroll_canvas.yview_scroll(d, 'units')
            )

        self._populate_sidebar()

        # ── Right panel ───────────────────────────────────────────────────
        right = tk.Frame(paned, bg=C['bg'])
        paned.add(right, minsize=600)

        self._stats_var = tk.StringVar(value='Select a topic')
        tk.Label(
            right, textvariable=self._stats_var,
            bg=C['bg'], fg=C['text_dim'],
            font=('Monospace', 9), anchor='w', padx=12, pady=6,
        ).pack(fill=tk.X)

        ttk.Separator(right, orient='horizontal').pack(fill=tk.X, padx=4)

        self._fig = Figure(facecolor=C['bg'])
        self._ax = self._fig.add_subplot(211)
        self._ax_bag = self._fig.add_subplot(212, sharex=self._ax)
        self._style_axes()

        self._canvas_fig = FigureCanvasTkAgg(self._fig, master=right)
        self._canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Navigation toolbar — provides rect-zoom (magnifier), pan, and Home
        toolbar_frame = tk.Frame(right, bg=C['bg'])
        toolbar_frame.pack(fill=tk.X, padx=4, pady=(0, 2))
        self._toolbar = NavigationToolbar2Tk(self._canvas_fig, toolbar_frame)
        self._toolbar.update()

    def _open_time_diff_checker(self):
        try:
            from time_diff_checker import TimeDiffCheckerDialog
        except ImportError as exc:
            from tkinter import messagebox
            messagebox.showerror(
                'Import Error',
                f'Could not import time_diff_checker.py:\n{exc}\n\n'
                'Make sure time_diff_checker.py is in the same directory and '
                'opencv-python and scipy are installed.',
                parent=self.root,
            )
            return
        TimeDiffCheckerDialog(self.root, self.bag_path, self.stats)

    def _populate_sidebar(self):
        for topic in sorted(self.stats.keys()):
            s = self.stats[topic]
            freq_str = f'{s["avg_freq"]:.2f} Hz' if s['avg_freq'] > 0 else 'N/A'
            fg = C['warn'] if s['time_ref_outlier'] else C['text']

            tk.Radiobutton(
                self._radio_frame,
                text=f'{topic}\n  avg: {freq_str}',
                variable=self.selected_topic,
                value=topic,
                bg=C['sidebar_bg'],
                fg=fg,
                selectcolor=C['sidebar_bg'],
                activebackground=C['sidebar_bg'],
                activeforeground=C['accent'],
                font=('Monospace', 8),
                anchor='w',
                justify=tk.LEFT,
                indicatoron=True,
                command=self._on_topic_select,
                padx=8, pady=3,
                wraplength=300,
            ).pack(fill=tk.X, pady=1)

    # ── Axes styling ──────────────────────────────────────────────────────────

    def _style_axes(self):
        for ax in (self._ax, self._ax_bag):
            ax.set_facecolor(C['bg'])
            ax.tick_params(colors=C['text'], labelsize=8)
            ax.xaxis.label.set_color(C['text'])
            ax.yaxis.label.set_color(C['text'])
            ax.title.set_color(C['text'])
            for spine in ax.spines.values():
                spine.set_color(C['grid'])
            ax.grid(True, color=C['grid'], linestyle='--', linewidth=0.5, zorder=0)

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_topic_select(self):
        topic = self.selected_topic.get()
        if not topic or topic not in self.stats:
            return
        s = self.stats[topic]
        self._update_stats_bar(s)
        self._redraw_plot(topic, s)

    def _update_stats_bar(self, s: dict):
        n      = len(s['stamps'])
        freq   = f"{s['avg_freq']:.3f} Hz"  if s['avg_freq'] > 0      else 'N/A'
        avg_dt = f"{s['avg_diff']*1e3:.3f} ms" if not np.isnan(s['avg_diff']) else 'N/A'
        std_dt = f"{s['std_diff']*1e3:.3f} ms" if not np.isnan(s['std_diff']) else 'N/A'
        src    = 'header stamp' if s['has_header'] else 'bag receipt time'
        ref    = '  ⚠ DIFFERENT TIME REFERENCE' if s['time_ref_outlier'] else ''
        self._stats_var.set(
            f'  msgs: {n}   freq: {freq}   mean Δt: {avg_dt}   σ(Δt): {std_dt}'
            f'   [{src}]{ref}'
        )

    def _redraw_plot(self, topic: str, s: dict):
        self._ax.clear()
        self._ax_bag.clear()
        self._style_axes()

        diffs  = s['diffs']
        stamps = s['stamps']

        # ── Top subplot: header / chosen stamps ───────────────────────────
        ax = self._ax
        if len(diffs) == 0:
            ax.text(
                0.5, 0.5, 'Not enough data',
                transform=ax.transAxes, ha='center', va='center',
                color=C['text_dim'], fontsize=13,
            )
        else:
            stamps_sorted = np.sort(stamps)
            raw_diffs = np.diff(stamps_sorted)
            mask = raw_diffs > 0
            x = (stamps_sorted[1:] - stamps_sorted[0])[mask]
            diffs_ms = raw_diffs[mask] * 1e3

            ax.scatter(x, diffs_ms, s=6, color=C['line'], alpha=0.75,
                       zorder=3, label='Δt per gap')

            avg_ms = float(np.mean(diffs_ms))
            std_ms = float(np.std(diffs_ms))

            ax.axhline(
                avg_ms, color=C['avg_line'], linewidth=1.8,
                linestyle='--', zorder=4,
                label=f'mean Δt = {avg_ms:.2f} ms',
            )

            if std_ms > 0:
                ax.fill_between(
                    [x[0], x[-1]],
                    avg_ms - std_ms, avg_ms + std_ms,
                    color=C['avg_line'], alpha=0.12, zorder=2,
                    label=f'±1σ = {std_ms:.2f} ms',
                )

            ax.set_ylabel('Δt  (ms)\n[header stamp]')
            ax.legend(
                loc='upper right', fontsize=8,
                facecolor='#313244', edgecolor=C['grid'],
                labelcolor=C['text'],
            )

            y_lo = max(0.0, avg_ms - 5.0 * std_ms)
            y_hi = avg_ms + 5.0 * std_ms
            if y_hi > y_lo:
                ax.set_ylim(y_lo, y_hi)

        title = topic if len(topic) <= 70 else '…' + topic[-67:]
        ax.set_title(title, fontsize=9, pad=8)

        # ── Bottom subplot: bag receipt time diffs ────────────────────────
        ax2 = self._ax_bag
        bag_stamps = s.get('bag_stamps', np.array([]))
        if len(bag_stamps) >= 2:
            bs_sorted = np.sort(bag_stamps)
            bd = np.diff(bs_sorted)
            bmask = bd > 0
            bx = (bs_sorted[1:] - bs_sorted[0])[bmask]
            bd_ms = bd[bmask] * 1e3

            ax2.scatter(bx, bd_ms, s=6, color='#cba6f7', alpha=0.75,
                        zorder=3, label='Δt per gap')

            bavg = float(np.mean(bd_ms))
            bstd = float(np.std(bd_ms))

            ax2.axhline(
                bavg, color='#f9e2af', linewidth=1.8,
                linestyle='--', zorder=4,
                label=f'mean Δt = {bavg:.2f} ms',
            )
            if bstd > 0:
                ax2.fill_between(
                    [bx[0], bx[-1]],
                    bavg - bstd, bavg + bstd,
                    color='#f9e2af', alpha=0.12, zorder=2,
                    label=f'±1σ = {bstd:.2f} ms',
                )
                by_lo = max(0.0, bavg - 5.0 * bstd)
                by_hi = bavg + 5.0 * bstd
                if by_hi > by_lo:
                    ax2.set_ylim(by_lo, by_hi)

            ax2.set_xlabel('Time since first message  (s)')
            ax2.set_ylabel('Δt  (ms)\n[bag receipt]')
            ax2.legend(
                loc='upper right', fontsize=8,
                facecolor='#313244', edgecolor=C['grid'],
                labelcolor=C['text'],
            )
        else:
            ax2.text(
                0.5, 0.5, 'No bag receipt time data',
                transform=ax2.transAxes, ha='center', va='center',
                color=C['text_dim'], fontsize=11,
            )
            ax2.set_ylabel('Δt  (ms)\n[bag receipt]')

        self._fig.tight_layout()
        self._canvas_fig.draw()
        self._toolbar.update()


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Sanity-check a ROS2 bag by visualising per-topic message timing.',
    )
    parser.add_argument(
        'bag',
        help='Path to the ROS2 bag (directory, .db3 file, or .mcap file)',
    )
    args = parser.parse_args()

    bag_path = os.path.expanduser(args.bag)
    if not os.path.exists(bag_path):
        sys.exit(f'[ERROR] Bag path not found: {bag_path}')

    print(f'[bag_checker] Reading: {bag_path}')
    print('[bag_checker] Deserialising messages — this may take a moment…')

    try:
        topic_data = read_bag(bag_path)
    except Exception as exc:
        sys.exit(f'[ERROR] Could not read bag: {exc}')

    if not topic_data:
        sys.exit('[ERROR] No topics found in bag.')

    print(f'[bag_checker] {len(topic_data)} topics found.  Computing statistics…')
    stats = compute_stats(topic_data)

    outliers = [t for t, s in stats.items() if s['time_ref_outlier']]
    if outliers:
        print('[bag_checker] WARNING — topics with a different time reference:')
        for t in outliers:
            print(f'  {t}')

    print('[bag_checker] Launching UI…')
    root = tk.Tk()
    BagCheckerApp(root, stats, bag_path=bag_path)
    root.mainloop()


if __name__ == '__main__':
    main()
