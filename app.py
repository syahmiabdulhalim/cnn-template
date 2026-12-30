"""Tkinter GUI: upload an image or capture from camera, then predict.

Run after training:
    python app.py
"""
import io
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from PIL import Image, ImageTk

from config import APP_TITLE, LABELS_FILENAME, MODEL_FILENAME

MODEL_PATH = ROOT_DIR / "models" / MODEL_FILENAME
LABELS_PATH = ROOT_DIR / "models" / LABELS_FILENAME
CAPTURE_PATH = ROOT_DIR / "outputs" / "camera_capture.jpg"


class ImageClassifierApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("560x620")
        self.minsize(480, 560)

        self.model = None
        self.class_names = []
        self.current_image = None
        self.preview = None
        self.photo = None
        self.box = None

        tk.Label(self, text=APP_TITLE, font=("Arial", 18, "bold")).pack(pady=16)
        self.canvas = tk.Canvas(self, width=420, height=320, relief="groove", borderwidth=0, highlightthickness=1)
        self.canvas.create_text(210, 160, text="No image selected")
        self.canvas.pack(padx=20, pady=8)
        self.canvas.bind("<ButtonPress-1>", self.start_selection)
        self.canvas.bind("<B1-Motion>", self.drag_selection)
        tk.Label(self, text="Drag a square around the subject for the best result. Click to clear.").pack()

        button_frame = tk.Frame(self)
        button_frame.pack(pady=10)
        tk.Button(button_frame, text="Upload Image", width=16, command=self.choose_image).grid(row=0, column=0, padx=6)
        tk.Button(button_frame, text="Use Camera", width=16, command=self.capture_image).grid(row=0, column=1, padx=6)
        tk.Button(button_frame, text="Identify Image", width=16, command=self.identify).grid(row=0, column=2, padx=6)

        self.result = tk.Label(self, text="Train the model first, then upload an image.", wraplength=500, justify="center")
        self.result.pack(padx=20, pady=14)

    def show_preview(self, path: Path):
        self.photo = Image.open(path).convert("RGB")
        image = self.photo.copy()
        image.thumbnail((420, 320))
        self.preview = ImageTk.PhotoImage(image)
        self.box = None
        self.canvas.config(width=image.width, height=image.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.preview, anchor="nw")
        self.current_image = path
        self.result.config(text=f"Selected: {path.name}")

    def start_selection(self, event):
        self.start = (event.x, event.y)
        self.box = None
        self.canvas.delete("selection")

    def drag_selection(self, event):
        if self.photo is None:
            return
        x, y = self.start
        left, up = event.x < x, event.y < y
        size = min(
            max(abs(event.x - x), abs(event.y - y)),
            x if left else self.preview.width() - x,
            y if up else self.preview.height() - y,
        )
        x, y = x - size if left else x, y - size if up else y
        self.box = (x, y, x + size, y + size) if size >= 10 else None
        self.canvas.delete("selection")
        if self.box:
            self.canvas.create_rectangle(*self.box, outline="white", width=3, tags="selection")

    def selected_image(self):
        """The selected square as an in-memory PNG, or the whole file."""
        if self.box is None:
            return self.current_image
        scale = self.photo.width / self.preview.width()
        buffer = io.BytesIO()
        self.photo.crop([round(v * scale) for v in self.box]).save(buffer, "PNG")
        buffer.seek(0)
        return buffer

    def choose_image(self):
        filename = filedialog.askopenfilename(
            title="Choose image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if filename:
            self.show_preview(Path(filename))

    def capture_image(self):
        try:
            import cv2
        except ImportError:
            messagebox.showerror("OpenCV missing", "Install it with: pip install opencv-python")
            return

        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            messagebox.showerror("Camera error", "Camera could not be opened.")
            return

        self.result.config(text="Camera open: press C to capture, Q to cancel.")
        self.update_idletasks()
        captured = False
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break
                cv2.imshow("Camera - C capture, Q cancel", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c"):
                    CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(CAPTURE_PATH), frame)
                    captured = True
                    break
                if key == ord("q"):
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()

        if captured:
            self.show_preview(CAPTURE_PATH)

    def load_model(self):
        if self.model is not None:
            return True
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            messagebox.showerror("Model not found", "Run this first:\npython src/train.py")
            return False

        self.result.config(text="Loading model...")
        self.update_idletasks()
        import tensorflow as tf
        self.class_names = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        self.model = tf.keras.models.load_model(MODEL_PATH)
        return True

    def identify(self):
        if self.current_image is None:
            messagebox.showwarning("No image", "Upload or capture an image first.")
            return
        if not self.load_model():
            return

        from predict import predict_image
        results = predict_image(self.model, self.class_names, self.selected_image())
        top_name, top_score = results[0]
        top_three = "\n".join(f"{name}: {score:.2%}" for name, score in results[:3])
        self.result.config(text=f"Prediction: {top_name} ({top_score:.2%})\n\nTop 3:\n{top_three}")


if __name__ == "__main__":
    ImageClassifierApp().mainloop()
