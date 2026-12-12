"""
SandSight - Raspberry Pi camera + sediment analysis backend.

Camera:
  Raspberry Pi Camera Module 3
  Picamera2
  Live MJPEG preview
  Capture button saves a JPG into uploads/

Analysis:
  Existing image_utils.py pipeline
  D10 / D50 / D90
  History + CSV + GeoJSON + particle export
"""

import io
import json
import csv
import uuid
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, request, jsonify, send_file, url_for
from werkzeug.utils import secure_filename

from picamera2 import Picamera2
from libcamera import controls

from image_utils import (
    validate_image,
    analyze_particles,
    calibration_from_reference,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "history.json"

UPLOAD_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

camera = Picamera2()

camera.configure(
    camera.create_video_configuration(
        main={
            "size": (1920, 1080),
            "format": "RGB888",
        },
        controls={
            "AwbEnable": True,
        },
    )
)

camera.start()
time.sleep(2)

# Camera Module 3 autofocus
try:
    camera.set_controls({
        "AfMode": controls.AfModeEnum.Continuous,
        "AfRange": controls.AfRangeEnum.Full,
        "AfSpeed": controls.AfSpeedEnum.Fast,
        "AwbEnable": True,
    })
except Exception as exc:
    print("Autofocus control warning:", exc)

time.sleep(2)

camera_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_history():
    if HISTORY_FILE.exists():
        try:
            with HISTORY_FILE.open() as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_history(records):
    with HISTORY_FILE.open("w") as f:
        json.dump(records, f, indent=2)


def classify_sediment(d50):
    if d50 is None:
        return "Unknown"
    if d50 < 0.0625:
        return "Clay / Silt"
    if d50 < 0.25:
        return "Very Fine – Fine Sand"
    if d50 < 0.50:
        return "Medium Sand"
    if d50 < 1.00:
        return "Coarse Sand"
    return "Very Coarse Sand / Gravel"


def sorting_coefficient(d10, d90):
    if not d10 or not d90 or d10 <= 0:
        return "Unknown"
    ratio = d90 / d10
    if ratio < 2:
        return "Well Sorted"
    if ratio < 4:
        return "Moderately Sorted"
    return "Poorly Sorted"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Camera endpoints
# ---------------------------------------------------------------------------

def camera_frames():
    while True:
        with camera_lock:
            frame = camera.capture_array()

        # Picamera2 RGB888 is BGR-ordered in memory for OpenCV use.
        # Do not add cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) here.
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 82],
        )

        if not ok:
            continue

        jpg = encoded.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
            + jpg + b"\r\n"
        )


@app.route("/camera/stream")
def camera_stream():
    return Response(
        camera_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


@app.route("/camera/capture", methods=["POST"])
def camera_capture():
    """Capture one image from the Raspberry Pi Camera Module 3."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"CAM_{stamp}_{uuid.uuid4().hex[:6].upper()}.jpg"
    path = UPLOAD_DIR / secure_filename(filename)

    try:
        with camera_lock:
            # Give autofocus a moment before taking the image.
            try:
                camera.set_controls({
                    "AfMode": controls.AfModeEnum.Continuous,
                    "AfRange": controls.AfRangeEnum.Full,
                    "AfSpeed": controls.AfSpeedEnum.Fast,
                })
            except Exception:
                pass

            time.sleep(0.4)
            camera.capture_file(str(path))

        return jsonify({
            "success": True,
            "filename": filename,
            "url": url_for("uploaded_image", filename=filename),
        })

    except Exception as exc:
        return jsonify({
            "success": False,
            "error": f"Camera capture failed: {exc}",
        }), 500


@app.route("/uploads/<path:filename>")
def uploaded_image(filename):
    path = UPLOAD_DIR / secure_filename(filename)
    if not path.exists():
        return jsonify({"error": "Image not found"}), 404
    return send_file(path, mimetype="image/jpeg")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    image_bytes = file.read()

    valid, issues = validate_image(image_bytes)
    if not valid:
        return jsonify({
            "error": "Image quality check failed",
            "issues": issues,
        }), 422

    # Calibration
    try:
        ref_px = float(request.form.get("ref_px", 0))
        ref_mm = float(request.form.get("ref_mm", 0))

        if ref_px > 0 and ref_mm > 0:
            px_per_mm = calibration_from_reference(ref_px, ref_mm)
        else:
            px_per_mm = float(request.form.get("px_per_mm", 50.0))

    except (ValueError, ZeroDivisionError):
        px_per_mm = 50.0

    px_per_mm = max(1.0, px_per_mm)

    # ROI
    roi_rect = None

    try:
        rx = int(request.form.get("roi_x", -1))
        ry = int(request.form.get("roi_y", -1))
        rw = int(request.form.get("roi_w", -1))
        rh = int(request.form.get("roi_h", -1))

        if rx >= 0 and ry >= 0 and rw > 0 and rh > 0:
            roi_rect = (rx, ry, rw, rh)

    except (ValueError, TypeError):
        pass

    roi_margins = None

    try:
        mt = float(request.form.get("roi_top", 0.05))
        mb = float(request.form.get("roi_bottom", 0.12))
        ml = float(request.form.get("roi_left", 0.03))
        mr = float(request.form.get("roi_right", 0.03))
        roi_margins = (mt, mb, ml, mr)

    except (ValueError, TypeError):
        pass

    use_watershed = request.form.get("watershed", "true").lower() != "false"

    cv_result = analyze_particles(
        image_bytes,
        px_per_mm=px_per_mm,
        roi_rect=roi_rect,
        roi_margins=roi_margins,
        use_watershed=use_watershed,
    )

    d10 = cv_result["d10"]
    d50 = cv_result["d50"]
    d90 = cv_result["d90"]

    try:
        lat = float(request.form.get("latitude", 0.0))
        lon = float(request.form.get("longitude", 0.0))
    except ValueError:
        lat, lon = 0.0, 0.0

    note = request.form.get("notes", "")

    sample_id = (
        f"SED_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:6].upper()}"
    )

    record = {
        "sample_id": sample_id,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "latitude": lat,
        "longitude": lon,
        "D10": d10,
        "D50": d50,
        "D90": d90,
        "mean_mm": cv_result["mean_mm"],
        "min_mm": cv_result["min_mm"],
        "max_mm": cv_result["max_mm"],
        "particle_count": cv_result["particle_count"],
        "px_per_mm": px_per_mm,
        "sediment_class": classify_sediment(d50),
        "sorting": sorting_coefficient(d10, d90),
        "notes": note,
        "warning": cv_result.get("warning", ""),
    }

    history = load_history()
    history.append(record)
    save_history(history)

    return jsonify({
        "success": True,
        "result": record,
        "seg_method": cv_result.get("seg_method", ""),
        "images": {
            "original": cv_result["img_original_b64"],
            "roi": cv_result["img_roi_b64"],
            "preprocessed": cv_result["img_preprocessed_b64"],
            "mask": cv_result["img_mask_b64"],
            "mask_clean": cv_result["img_mask_clean_b64"],
            "contours": cv_result["img_contours_b64"],
            "chart": cv_result["chart_b64"],
        },
        "sizes_mm": cv_result["sizes_mm"],
    })


@app.route("/predict", methods=["POST"])
def predict():
    return analyze()


# ---------------------------------------------------------------------------
# History + exports
# ---------------------------------------------------------------------------

@app.route("/history")
def history():
    return jsonify(load_history())


@app.route("/export/csv")
def export_csv():
    records = load_history()

    if not records:
        return jsonify({"error": "No data to export"}), 404

    buf = io.StringIO()

    fieldnames = [
        "sample_id", "timestamp", "latitude", "longitude",
        "D10", "D50", "D90", "mean_mm", "min_mm", "max_mm",
        "particle_count", "px_per_mm", "sediment_class", "sorting",
        "notes",
    ]

    writer = csv.DictWriter(
        buf,
        fieldnames=fieldnames,
        extrasaction="ignore",
    )

    writer.writeheader()
    writer.writerows(records)
    buf.seek(0)

    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"sand_grain_data_{datetime.utcnow():%Y%m%d}.csv",
    )


@app.route("/export/geojson")
def export_geojson():
    records = load_history()

    if not records:
        return jsonify({"error": "No data to export"}), 404

    features = []

    for r in records:
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [r["longitude"], r["latitude"]],
            },
            "properties": {
                k: v for k, v in r.items()
                if k not in ("latitude", "longitude")
            },
        })

    payload = {
        "type": "FeatureCollection",
        "features": features,
    }

    buf = io.BytesIO(
        json.dumps(payload, indent=2).encode()
    )

    return send_file(
        buf,
        mimetype="application/geo+json",
        as_attachment=True,
        download_name=f"sand_grain_data_{datetime.utcnow():%Y%m%d}.geojson",
    )


@app.route("/export/particles", methods=["POST"])
def export_particles():
    data = request.json or {}
    sizes = data.get("sizes_mm", [])

    if not sizes:
        return jsonify({"error": "No particle data"}), 404

    buf = io.StringIO()
    buf.write("particle_id,ecd_mm\n")

    for i, size in enumerate(sizes, 1):
        buf.write(f"{i},{size}\n")

    buf.seek(0)

    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="particle_sizes.csv",
    )


if __name__ == "__main__":
    print("SandSight")
    print("Camera: Raspberry Pi Camera Module 3")
    print("Preview: 1920x1080")
    print("Autofocus: Continuous / Full / Fast")
    print("Server: http://0.0.0.0:5002")

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5002,
        threaded=True,
    )
