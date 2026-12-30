"""Browser GUI: upload an image or use the webcam, then predict.

Run after training:
    python web.py
"""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import tensorflow as tf

from config import APP_TITLE, LABELS_FILENAME, MODEL_DIR, MODEL_FILENAME
from predict import load_labels, predict_image

PORT = 8000
MAX_UPLOAD = 20 * 1024 * 1024

PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light dark; --line: light-dark(#cfd6d2, #3a4541); --accent: light-dark(#17614a, #7fd0b0); }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 560px; margin: 0 auto; padding: 32px 16px;
         background: light-dark(#f6f8f7, #161b19); color: light-dark(#1b2421, #e6ecea); }
  h1 { font-size: 28px; margin: 0 0 16px; }
  #stage { height: 340px; border: 1px solid var(--line); border-radius: 8px; display: grid; place-items: center; overflow: hidden; }
  #stage video { width: 100%; height: 340px; object-fit: contain; }
  #photo { max-width: 100%; max-height: 340px; touch-action: none; cursor: crosshair; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0; }
  button { font: inherit; padding: 8px 16px; border: 1px solid var(--line); border-radius: 6px; background: transparent; color: inherit; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  .row { display: grid; grid-template-columns: 90px 1fr 60px; gap: 12px; align-items: center; margin: 8px 0; }
  .row span:last-child { text-align: right; font-variant-numeric: tabular-nums; }
  progress { width: 100%; accent-color: var(--accent); }
  [hidden] { display: none !important; }
</style>
<h1>__TITLE__</h1>
<div id="stage">
  <span id="empty">No image selected</span>
  <canvas id="photo" tabindex="0" role="application" aria-label="Selected image. Arrow keys move the selection, plus and minus resize it." hidden></canvas>
  <video id="video" autoplay playsinline muted hidden></video>
</div>
<div class="actions">
  <button id="upload">Upload image</button>
  <button id="camera">Use camera</button>
  <button id="capture" hidden>Capture</button>
  <button id="whole" hidden>Use whole image</button>
  <input id="file" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" aria-label="Image file" hidden>
</div>
<p>For the best result, drag a square around the subject so it fills the selection.</p>
<p id="status" role="status">Upload an image to identify it.</p>
<div id="results"></div>
<script>
const $ = id => document.getElementById(id);
const photo = $("photo"), view = photo.getContext("2d");
let latest = 0, bitmap = null, box = null, start = null;

function show(id) {
  for (const x of ["empty", "photo", "video"]) $(x).hidden = x !== id;
  $("capture").hidden = id !== "video";
  $("whole").hidden = id !== "photo";
}
function stopCamera() {
  $("video").srcObject?.getTracks().forEach(t => t.stop());
  $("video").srcObject = null;
}
function draw() {
  view.drawImage(bitmap, 0, 0, photo.width, photo.height);
  if (!box) return;
  view.fillStyle = "rgba(0, 0, 0, .55)";
  view.beginPath();
  view.rect(0, 0, photo.width, photo.height);
  view.rect(box.x, box.y, box.size, box.size);
  view.fill("evenodd");
  view.strokeStyle = "#fff";
  view.lineWidth = photo.width / 200;
  view.strokeRect(box.x, box.y, box.size, box.size);
}
async function load(source) {
  const request = ++latest;
  $("results").replaceChildren();
  let loaded;
  try {
    loaded = await createImageBitmap(source);
  } catch {
    if (request === latest) $("status").textContent = "Could not read that file. Use a JPG, PNG, WebP or BMP image.";
    return;
  }
  if (request !== latest) return;
  stopCamera();  // only after the frame is copied
  bitmap = loaded;
  box = null;
  const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
  photo.width = Math.round(bitmap.width * scale);
  photo.height = Math.round(bitmap.height * scale);
  show("photo");
  draw();
  identify();
}
async function identify() {
  const request = ++latest, k = bitmap.width / photo.width, out = document.createElement("canvas");
  const [x, y, w, h] = box ? [box.x * k, box.y * k, box.size * k, box.size * k] : [0, 0, bitmap.width, bitmap.height];
  const scale = Math.min(1, 1024 / Math.max(w, h));
  out.width = Math.max(1, Math.round(w * scale));
  out.height = Math.max(1, Math.round(h * scale));
  out.getContext("2d").drawImage(bitmap, x, y, w, h, 0, 0, out.width, out.height);
  const area = box ? "selected area" : "whole image";
  $("status").textContent = "Identifying...";
  let data;
  try {
    const blob = await new Promise(done => out.toBlob(done, "image/jpeg", 0.92));
    data = await (await fetch("/predict", { method: "POST", body: blob })).json();
  } catch {
    data = { error: "Server not reachable. Is web.py still running?" };
  }
  if (request !== latest) return;
  $("results").replaceChildren();
  if (data.error) { $("status").textContent = data.error; return; }
  $("status").textContent = `Prediction: ${data[0][0]} (${(data[0][1] * 100).toFixed(1)}%), from the ${area}`;
  for (const [name, score] of data) {
    const row = document.createElement("div"), label = document.createElement("span"),
          bar = document.createElement("progress"), value = document.createElement("span");
    row.className = "row";
    label.textContent = name;
    bar.value = score;
    bar.setAttribute("aria-label", name);
    value.textContent = (score * 100).toFixed(1) + "%";
    row.append(label, bar, value);
    $("results").append(row);
  }
}
function point(e) {
  const r = photo.getBoundingClientRect(), clamp = (v, max) => Math.min(max, Math.max(0, v));
  return { x: clamp((e.clientX - r.left) * photo.width / r.width, photo.width),
           y: clamp((e.clientY - r.top) * photo.height / r.height, photo.height) };
}
photo.onpointerdown = e => { start = point(e); photo.setPointerCapture(e.pointerId); };
photo.onpointermove = e => {
  if (!start) return;
  const p = point(e), left = p.x < start.x, up = p.y < start.y;
  const size = Math.min(Math.max(Math.abs(p.x - start.x), Math.abs(p.y - start.y)),
                        left ? start.x : photo.width - start.x, up ? start.y : photo.height - start.y);
  box = { x: left ? start.x - size : start.x, y: up ? start.y - size : start.y, size };
  draw();
};
photo.onpointerup = photo.onpointercancel = () => {
  if (!start) return;
  start = null;
  if (!box) return;
  if (box.size < Math.min(photo.width, photo.height) / 20) box = null;  // a click, not a selection
  draw();
  identify();
};
photo.onkeydown = e => {
  const short = Math.min(photo.width, photo.height), step = short / 20;
  const move = { ArrowLeft: [-1, 0, 0], ArrowRight: [1, 0, 0], ArrowUp: [0, -1, 0], ArrowDown: [0, 1, 0],
                 "+": [-.5, -.5, 1], "=": [-.5, -.5, 1], "-": [.5, .5, -1] }[e.key];
  if (!move) return;
  e.preventDefault();
  const b = box ?? { x: (photo.width - short / 2) / 2, y: (photo.height - short / 2) / 2, size: short / 2 };
  const size = Math.min(short, Math.max(step * 2, b.size + move[2] * step));
  box = { size, x: Math.min(photo.width - size, Math.max(0, b.x + move[0] * step)),
          y: Math.min(photo.height - size, Math.max(0, b.y + move[1] * step)) };
  draw();
  identify();
};
$("whole").onclick = () => { box = null; draw(); identify(); };
$("upload").onclick = () => $("file").click();
$("file").onchange = e => { if (e.target.files[0]) load(e.target.files[0]); e.target.value = ""; };
$("camera").onclick = async () => {
  try {
    stopCamera();
    $("video").srcObject = await navigator.mediaDevices.getUserMedia({ video: true });
    latest++;
    show("video");
    $("results").replaceChildren();
    $("status").textContent = "Fill the frame with the subject, then press Capture.";
  } catch (e) {
    $("status").textContent = "Camera could not be opened: " + e.message;
  }
};
$("capture").onclick = () => { if ($("video").videoWidth) load($("video")); };
</script>
</html>""".replace("__TITLE__", APP_TITLE)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body: str):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply_error(self, status, message):
        self.close_connection = True
        self.reply(status, "application/json", json.dumps({"error": message}))

    def do_GET(self):
        if self.path != "/":
            return self.reply_error(404, "Not found")
        self.reply(200, "text/html; charset=utf-8", PAGE)

    def do_POST(self):
        if self.path != "/predict":
            return self.reply_error(404, "Not found")
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or not 0 < int(length) <= MAX_UPLOAD:
            return self.reply_error(413, "Image must be between 1 byte and 20 MB.")
        body = self.rfile.read(int(length))
        try:
            with self.server.lock:
                results = predict_image(self.server.model, self.server.class_names, io.BytesIO(body))
        except Exception as error:
            self.log_error("predict failed: %r", error)
            return self.reply_error(400, "Could not read that file. Use a JPG, PNG, WebP or BMP image.")
        self.reply(200, "application/json", json.dumps(results))


def main():
    model_path = MODEL_DIR / MODEL_FILENAME
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Run: python src/train.py")
    # Local only: not reachable from other devices on the network.
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.lock = threading.Lock()
    server.class_names = load_labels(MODEL_DIR / LABELS_FILENAME)
    server.model = tf.keras.models.load_model(model_path)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
