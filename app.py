import base64
import json
import os
import time
import uuid

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from werkzeug.exceptions import HTTPException

from report_service import (
    BASE_DIR,
    CAPTURED_IMAGES_DIR,
    DETECTIONS_CSV,
    DETECTIONS_JSON,
    PDF_REPORTS_DIR,
    delete_detection_by_id,
    detect_pothole_from_array,
    ensure_storage_dirs,
    generate_summary_pdf,
    imread_unicode,
    imwrite_unicode,
    load_detections,
    record_pothole_detection,
    reverse_geocode_coords,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB max upload

PENDING_DIR = os.path.join(BASE_DIR, "records", ".pending")
PENDING_TTL_SECONDS = 3600  # Clean up unconfirmed staged images older than 1 hour
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MIMETYPES = {"image/jpeg", "image/png", "image/bmp", "image/x-ms-bmp", "image/webp"}


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({"error": "Image file exceeds the 25 MB upload limit."}), 413


@app.errorhandler(Exception)
def handle_unexpected_error(err):
    if isinstance(err, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": err.description or err.name}), err.code
        return err
    if request.path.startswith("/api/"):
        return jsonify({"error": f"Internal server error: {err}"}), 500
    raise err


def _ensure_pending_dir():
    os.makedirs(PENDING_DIR, exist_ok=True)
    now = time.time()
    try:
        for fname in os.listdir(PENDING_DIR):
            fpath = os.path.join(PENDING_DIR, fname)
            if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > PENDING_TTL_SECONDS:
                os.remove(fpath)
    except OSError:
        pass


def _enrich_record_urls(rec: dict) -> dict:
    enriched = dict(rec)
    rec_img = rec.get("recorded_image", "")
    ann_img = rec.get("annotated_image", "")
    pdf_rep = rec.get("pdf_report", "")
    txt_rep = rec.get("txt_report", "")

    enriched["image_url"] = f"/records/images/{rec_img}" if rec_img else ""
    enriched["annotated_image_url"] = (
        f"/records/images/{ann_img}" if ann_img else enriched["image_url"]
    )
    enriched["pdf_url"] = f"/records/reports/{pdf_rep}" if pdf_rep else ""
    if txt_rep:
        enriched["txt_url"] = f"/records/reports/{txt_rep}"
    return enriched


@app.route("/")
def index():
    ensure_storage_dirs()
    records = [_enrich_record_urls(r) for r in reversed(load_detections())]
    return render_template("index.html", initial_records=records)


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """
    Step 1: Analyze an uploaded road image or live camera snapshot.
    Whenever a pothole is detected, stage the image and ask the user
    for the road location before recording evidence and generating reports.
    """
    source_mode = request.form.get("source_mode", "Image Upload").strip() or "Image Upload"

    if "image" not in request.files:
        return jsonify({"error": "Please select or capture a road image."}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "No image file provided."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    mime = (file.mimetype or "").lower()
    if ext not in ALLOWED_EXTENSIONS and mime not in ALLOWED_MIMETYPES:
        return (
            jsonify(
                {
                    "error": f"Unsupported file format '{ext or mime}'. Allowed: JPG, PNG, BMP, WEBP."
                }
            ),
            400,
        )

    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded image file is empty."}), 400

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return jsonify({"error": "Could not decode the provided image."}), 400

    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16:
        return jsonify({"error": f"Image resolution ({w}x{h}px) is too small to inspect."}), 400

    try:
        result = detect_pothole_from_array(img_bgr)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    preview_b64 = (
        f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"
        if ok
        else ""
    )

    response_payload = {
        **result,
        "source_mode": source_mode,
        "original_filename": file.filename,
        "preview_data_url": preview_b64,
    }

    if result["is_pothole"]:
        _ensure_pending_dir()
        token = uuid.uuid4().hex
        staged_img_path = os.path.join(PENDING_DIR, f"{token}.jpg")
        staged_meta_path = os.path.join(PENDING_DIR, f"{token}.json")
        if not imwrite_unicode(staged_img_path, img_bgr):
            return jsonify({"error": "Failed to stage uploaded image on disk."}), 500
        with open(staged_meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "original_filename": file.filename,
                    "source_mode": source_mode,
                    "detection_info": result,
                },
                f,
            )
        response_payload["pending_token"] = token
        response_payload["prompt_location"] = True
    else:
        response_payload["prompt_location"] = False

    return jsonify(response_payload)


@app.route("/api/record", methods=["POST"])
def api_record():
    """
    Step 2 (Whenever a pothole is detected):
    1. Receives the road location entered by the user
    2. Records the raw & annotated images into records/images/
    3. Saves the detection result into detections.json & detections.csv
    4. Generates incident PDF & TXT reports plus updates the summary PDF report
    """
    payload = request.get_json(silent=True) or {}
    token = str(payload.get("pending_token", "")).strip()
    road_location = str(payload.get("road_location", "")).strip()
    notes = str(payload.get("notes", "")).strip()

    if not token or not token.isalnum():
        return jsonify({"error": "Invalid or expired detection session token."}), 400
    if not road_location:
        return jsonify({"error": "Please enter the road location."}), 400

    staged_img_path = os.path.join(PENDING_DIR, f"{token}.jpg")
    staged_meta_path = os.path.join(PENDING_DIR, f"{token}.json")
    legacy_meta_path = os.path.join(PENDING_DIR, f"{token}.txt")

    if not os.path.exists(staged_img_path):
        return (
            jsonify(
                {
                    "error": "Pending image not found or already recorded. Please scan again."
                }
            ),
            404,
        )

    img_bgr = imread_unicode(staged_img_path)
    if img_bgr is None:
        return jsonify({"error": "Failed to read staged image."}), 500

    original_filename = "road_image.jpg"
    source_mode = "Image Upload"
    detection_info = None

    if os.path.exists(staged_meta_path):
        try:
            with open(staged_meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                original_filename = meta.get("original_filename") or original_filename
                source_mode = meta.get("source_mode") or source_mode
                detection_info = meta.get("detection_info")
        except (OSError, json.JSONDecodeError):
            pass
    elif os.path.exists(legacy_meta_path):
        with open(legacy_meta_path, "r", encoding="utf-8") as f:
            original_filename = f.read().strip() or original_filename

    if not detection_info:
        detection_info = detect_pothole_from_array(img_bgr)

    record = record_pothole_detection(
        img_bgr=img_bgr,
        detection_info=detection_info,
        road_location=road_location,
        original_filename=original_filename,
        notes=notes,
        source_mode=source_mode,
    )

    for p in (staged_img_path, staged_meta_path, legacy_meta_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass

    return jsonify(
        {
            "message": "Pothole image recorded, result saved, and report generated.",
            "record": _enrich_record_urls(record),
            "summary_pdf_url": "/api/reports/summary.pdf",
        }
    )


@app.route("/api/reverse-geocode", methods=["GET"])
def api_reverse_geocode():
    try:
        lat = float(request.args.get("lat", ""))
        lon = float(request.args.get("lon", ""))
    except ValueError:
        return jsonify({"error": "Invalid latitude or longitude."}), 400

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return jsonify({"error": "Coordinates out of range."}), 400

    location_name = reverse_geocode_coords(lat, lon)
    if not location_name:
        return (
            jsonify(
                {
                    "error": "Could not resolve street/place name from coordinates. Please type the road name."
                }
            ),
            502,
        )

    return jsonify({"location_name": location_name, "lat": lat, "lon": lon})


@app.route("/api/detections", methods=["GET"])
def api_detections():
    records = [_enrich_record_urls(r) for r in reversed(load_detections())]
    return jsonify({"records": records, "count": len(records)})


@app.route("/api/detections/<detection_id>", methods=["DELETE"])
def api_delete_detection(detection_id: str):
    removed = delete_detection_by_id(detection_id)
    if not removed:
        return jsonify({"error": f"Detection '{detection_id}' not found."}), 404
    return jsonify({"message": f"Deleted {detection_id}", "deleted_id": detection_id})


@app.route("/api/reports/summary.pdf", methods=["GET"])
def download_summary_pdf():
    pdf_path = generate_summary_pdf()
    directory, filename = os.path.split(pdf_path)
    as_attachment = request.args.get("download", "1") == "1"
    return send_from_directory(directory, filename, as_attachment=as_attachment)


@app.route("/api/reports/detections.csv", methods=["GET"])
def download_csv():
    ensure_storage_dirs()
    if not os.path.exists(DETECTIONS_CSV):
        abort(404, description="No detections recorded yet.")
    directory, filename = os.path.split(DETECTIONS_CSV)
    return send_from_directory(directory, filename, as_attachment=True)


@app.route("/api/reports/detections.json", methods=["GET"])
def download_json():
    ensure_storage_dirs()
    if not os.path.exists(DETECTIONS_JSON):
        abort(404, description="No detections recorded yet.")
    directory, filename = os.path.split(DETECTIONS_JSON)
    return send_from_directory(directory, filename, as_attachment=True)


@app.route("/records/images/<path:filename>")
def serve_recorded_image(filename):
    return send_from_directory(CAPTURED_IMAGES_DIR, filename)


@app.route("/records/reports/<path:filename>")
def serve_report_file(filename):
    as_attachment = request.args.get("download", "0") == "1"
    return send_from_directory(PDF_REPORTS_DIR, filename, as_attachment=as_attachment)


if __name__ == "__main__":
    ensure_storage_dirs()
    print("\n====================================================")
    print("  Pothole Detection & Reporting Web UI")
    print("  Open in browser: http://127.0.0.1:5000")
    print("====================================================\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
