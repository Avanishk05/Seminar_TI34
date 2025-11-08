import tkinter as tk
from tkinter import filedialog, messagebox
import librosa
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter1d
import os

# ----------------------------
# Main Analysis and Plotting Function
# ----------------------------
def analyze_audio(file_path, ax, canvas):
    """
    Processes the selected audio file and draws the analysis plot on the given Matplotlib axis.
    """
    try:
        # ----------------------------
        # Configuration
        # ----------------------------
        window_sec = 1          # 1-second windows
        hop_sec = 0.5           # 50% overlap
        sr_target = 16000       # target sample rate
        window_length = int(window_sec * sr_target)
        hop_length = int(hop_sec * sr_target)

        # ----------------------------
        # Load audio
        # ----------------------------
        y, sr = librosa.load(file_path, sr=sr_target)
        chunks = [y[i:i + window_length] for i in range(0, len(y) - window_length + 1, hop_length)]
        
        if not chunks:
            messagebox.showwarning("Warning", "Audio file is too short for analysis with the current settings.")
            return

        # ----------------------------
        # Precompute features for relative scoring
        # ----------------------------
        rms_vals = np.array([float(np.mean(librosa.feature.rms(y=c))) for c in chunks])
        zcr_vals = np.array([float(np.mean(librosa.feature.zero_crossing_rate(y=c))) for c in chunks])
        pitch_vars = []
        for c in chunks:
            pitches, mags = librosa.piptrack(y=c, sr=sr)
            pitch_vals = pitches[pitches > 0]
            pitch_vars.append(float(np.var(pitch_vals)) if len(pitch_vals) > 0 else 0)
        pitch_vars = np.array(pitch_vars)

        # Normalize features to 0-1 for relative scoring
        rms_norm = (rms_vals - rms_vals.min()) / (rms_vals.max() - rms_vals.min() + 1e-8)
        zcr_norm = (zcr_vals - zcr_vals.min()) / (zcr_vals.max() - zcr_vals.min() + 1e-8)
        pitch_norm = (pitch_vars - pitch_vars.min()) / (pitch_vars.max() - pitch_vars.min() + 1e-8)

        # ----------------------------
        # Compute per-chunk labels using weighted scoring
        # ----------------------------
        raw_labels = []
        for i in range(len(chunks)):
            scores = {"long pause": 0, "fumble": 0, "shivering": 0, "fluent": 0}

            scores["long pause"] = max(0, 1 - rms_norm[i] * 5)
            scores["fumble"] = 0.5 * zcr_norm[i] + 0.3 * (1 - rms_norm[i])
            scores["shivering"] = 0.6 * pitch_norm[i] + 0.4 * rms_norm[i]
            scores["fluent"] = 0.5 * rms_norm[i] + 0.3 * (1 - zcr_norm[i]) + 0.2 * (1 - pitch_norm[i])

            label = max(scores, key=scores.get)
            raw_labels.append(label)

        # ----------------------------
        # Temporal smoothing
        # ----------------------------
        label_map = {"long pause": 0, "fumble": 1, "shivering": 2, "fluent": 3}
        inv_label_map = {v: k for k, v in label_map.items()}
        label_nums = np.array([label_map[l] for l in raw_labels])
        smoothed_nums = uniform_filter1d(label_nums, size=3, mode='nearest')
        smoothed_labels = [inv_label_map[int(round(n))] for n in smoothed_nums]

        # ----------------------------
        # Create color-coded graph
        # ----------------------------
        ax.clear()  # Clear previous plot
        colors = {
            "long pause": "red",
            "fumble": "purple",
            "shivering": "blue",
            "fluent": "green"
        }

        for i, label in enumerate(smoothed_labels):
            start = i * hop_sec
            end = start + window_sec
            ax.axvspan(start, end, color=colors[label], alpha=0.6)

        ax.set_xlim(0, len(y) / sr)
        ax.set_xlabel("Time (s)")
        ax.set_yticks([])
        ax.set_title("Speech Quality Timeline (Color-coded)")

        # ----------------------------
        # Legend below the graph
        # ----------------------------
        legend_elements = [
            Patch(facecolor="red", alpha=0.6, label="Long Pause"),
            Patch(facecolor="purple", alpha=0.6, label="Fumble (includes interjections)"),
            Patch(facecolor="blue", alpha=0.6, label="Shivering"),
            Patch(facecolor="green", alpha=0.6, label="Fluent Speech")
        ]
        ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=4, title="Speech Labels")

        # Adjust layout to prevent legend from being cut off
        ax.figure.tight_layout()
        ax.figure.subplots_adjust(bottom=0.3)

        canvas.draw()

    except Exception as e:
        messagebox.showerror("Error", f"An error occurred during analysis:\n{e}")


# ----------------------------
# Tkinter UI Setup
# ----------------------------
class SpeechAnalyzerApp:
    def __init__(self, master):
        self.master = master
        master.title("Speech Disfluency Analyzer")
        master.geometry("800x400")

        self.file_path = ""

        # --- UI Frames ---
        top_frame = tk.Frame(master, padx=10, pady=10)
        top_frame.pack(fill=tk.X)

        plot_frame = tk.Frame(master, padx=10, pady=10)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        # --- Top Frame Widgets ---
        self.select_button = tk.Button(top_frame, text="Select Audio File", command=self.select_file)
        self.select_button.pack(side=tk.LEFT, padx=(0, 10))

        self.file_label = tk.Label(top_frame, text="No file selected", fg="gray", anchor="w")
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.analyze_button = tk.Button(top_frame, text="Analyze and Plot", command=self.run_analysis, state=tk.DISABLED)
        self.analyze_button.pack(side=tk.RIGHT)

        # --- Plot Frame Widgets ---
        self.fig = Figure(figsize=(15, 2))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.ax.set_title("Select an audio file and click 'Analyze'")
        self.ax.set_yticks([])

    def select_file(self):
        """Opens a file dialog to select a WAV file."""
        path = filedialog.askopenfilename(
            title="Select a WAV audio file",
            filetypes=[("WAV files", "*.wav")]
        )
        if path:
            self.file_path = path
            self.file_label.config(text=os.path.basename(path), fg="black")
            self.analyze_button.config(state=tk.NORMAL)
            
    def run_analysis(self):
        """Wrapper function to call the main analysis logic."""
        if self.file_path:
            analyze_audio(self.file_path, self.ax, self.canvas)
        else:
            messagebox.showwarning("Warning", "Please select an audio file first.")

# --- Main execution ---
if __name__ == "__main__":
    root = tk.Tk()
    app = SpeechAnalyzerApp(root)
    root.mainloop()
