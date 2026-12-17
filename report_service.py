import csv
import json
import math
import os
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import joblib
import numpy as np
from fpdf import FPDF

from features import extract_pothole_features, normalize_bgr_image

IMG_SIZE = 128
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "pothole_model.pkl")

RECORDS_DIR = os.path.join(BASE_DIR, "records")
CAPTURED_IMAGES_DIR = os.path.join(RECORDS_DIR, "images")
PDF_REPORTS_DIR = os.path.join(RECORDS_DIR, "reports")
DETECTIONS_JSON = os.path.join(RECORDS_DIR, "detections.json")
DETECTIONS_CSV = os.path.join(RECORDS_DIR, "detections.csv")

_model_cache = None
_model_mtime = None
_STORAGE_LOCK = threading.RLock()


def imread_unicode(image_path: str) -> np.ndarray | None:
    """Read an image reliably on Windows even when the path contains Unicode characters."""
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        raw = np.fromfile(image_path, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(image_path)


def imwrite_unicode(image_path: str, img_bgr: np.ndarray, jpeg_quality: int = 94) -> bool:
    """Write an image reliably on Windows even when the path contains Unicode characters."""
    ext = os.path.splitext(image_path)[1].lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality] if ext in (".jpg", ".jpeg") else []
    try:
        ok, buf = cv2.imencode(ext, img_bgr, params)
        if not ok:
            return False
        buf.tofile(image_path)
        return True
    except Exception:
        return bool(cv2.imwrite(image_path, img_bgr))


def _atomic_replace(src_tmp: str, dst_path: str):
    """Atomically replace dst_path with src_tmp, retrying briefly on transient Windows file locks."""
    for attempt in range(4):
        try:
            os.replace(src_tmp, dst_path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.08 * (attempt + 1))


def ensure_storage_dirs():
    os.makedirs(CAPTURED_IMAGES_DIR, exist_ok=True)
    os.makedirs(PDF_REPORTS_DIR, exist_ok=True)


def get_model():
    global _model_cache, _model_mtime
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run train.py first."
        )
    current_mtime = os.path.getmtime(MODEL_PATH)
    if _model_cache is None or _model_mtime != current_mtime:
        _model_cache = joblib.load(MODEL_PATH)
        _model_mtime = current_mtime
    return _model_cache


def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    img_bgr = normalize_bgr_image(img_bgr)
    resized = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return (gray.flatten() / 255.0).reshape(1, -1)


def estimate_severity(confidence_pct: float, decision_score: float) -> str:
    if confidence_pct >= 88.0 or decision_score >= 2.0:
        return "High"
    if confidence_pct >= 68.0 or decision_score >= 0.75:
        return "Moderate"
    return "Low"


def _predict_single_view_proba(bundle: dict, img_bgr: np.ndarray) -> float:
    tab, full = extract_pothole_features(img_bgr)
    X_tab = tab.reshape(1, -1)
    X_full = full.reshape(1, -1)
    weights = bundle["weights"]
    models = bundle["models"]
    return float(
        weights["hgb"] * models["hgb"].predict_proba(X_tab)[0, 1]
        + weights["svm"] * models["svm"].predict_proba(X_full)[0, 1]
        + weights["mlp"] * models["mlp"].predict_proba(X_full)[0, 1]
        + weights["et"] * models["et"].predict_proba(X_tab)[0, 1]
    )


def detect_pothole_from_array(img_bgr: np.ndarray) -> dict:
    img_bgr = normalize_bgr_image(img_bgr)
    model = get_model()

    if isinstance(model, dict) and model.get("model_type") == "multiscale_cv_ensemble_v2":
        # Horizontal-flip Test-Time Augmentation (TTA) for left/right invariance
        p_orig = _predict_single_view_proba(model, img_bgr)
        p_flip = _predict_single_view_proba(model, cv2.flip(img_bgr, 1))
        prob_pothole = 0.5 * (p_orig + p_flip)
        threshold = float(model.get("threshold", 0.5))
        is_pothole = prob_pothole >= threshold
        pred = 1 if is_pothole else 0
        clamped_p = min(max(prob_pothole, 1e-5), 1.0 - 1e-5)
        raw_score = math.log(clamped_p / (1.0 - clamped_p))
        confidence = prob_pothole if is_pothole else (1.0 - prob_pothole)
    else:
        features = preprocess_image(img_bgr)
        pred = int(model.predict(features)[0])
        raw_score = float(model.decision_function(features)[0])
        prob_pothole = 1.0 / (1.0 + math.exp(-raw_score))
        is_pothole = pred == 1
        confidence = prob_pothole if is_pothole else (1.0 - prob_pothole)

    conf_pct = round(confidence * 100.0, 2)
    h, w = img_bgr.shape[:2]
    return {
        "is_pothole": is_pothole,
        "prediction_code": pred,
        "label": "POTHOLE DETECTED" if is_pothole else "NORMAL ROAD",
        "severity": estimate_severity(conf_pct, raw_score) if is_pothole else "None",
        "decision_score": round(raw_score, 4),
        "confidence_pct": conf_pct,
        "image_width": int(w),
        "image_height": int(h),
    }


def detect_pothole_from_path(image_path: str) -> tuple[np.ndarray, dict]:
    img = imread_unicode(image_path)
    if img is None:
        raise ValueError(f"Could not read image from path: {image_path}")
    return img, detect_pothole_from_array(img)


def _safe_ascii_overlay_text(value: str) -> str:
    """Normalize accented characters to clean ASCII for OpenCV Hershey font rendering."""
    if not value:
        return ""
    text = " ".join(str(value).splitlines())
    norm = unicodedata.normalize("NFKD", text)
    ascii_str = norm.encode("ascii", errors="ignore").decode("ascii")
    return ascii_str.strip() or text.encode("ascii", errors="replace").decode("ascii")


def create_annotated_evidence_image(
    img_bgr: np.ndarray,
    detection_id: str,
    road_location: str,
    timestamp_str: str,
    confidence_pct: float,
    severity: str,
) -> np.ndarray:
    """
    Create an annotated evidence copy of the road image with an inspection banner
    displaying detection ID, road location, confidence, severity, and timestamp.
    """
    img_bgr = normalize_bgr_image(img_bgr)
    h, w = img_bgr.shape[:2]
    target_w = max(w, 640)
    if w < target_w:
        scale = target_w / float(w)
        canvas_img = cv2.resize(
            img_bgr, (target_w, int(round(h * scale))), interpolation=cv2.INTER_CUBIC
        )
    else:
        canvas_img = img_bgr.copy()

    ch, cw = canvas_img.shape[:2]

    # Red alert border around road frame
    border_px = max(3, int(min(cw, ch) * 0.008))
    cv2.rectangle(
        canvas_img,
        (0, 0),
        (cw - 1, ch - 1),
        (38, 38, 220),  # BGR red
        thickness=border_px * 2,
    )

    # Top badge on image
    badge_h = max(32, int(ch * 0.075))
    overlay = canvas_img.copy()
    cv2.rectangle(overlay, (0, 0), (cw, badge_h), (18, 24, 39), -1)
    cv2.addWeighted(overlay, 0.82, canvas_img, 0.18, 0, canvas_img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    top_scale = max(0.5, min(0.85, cw / 1100.0))
    top_thick = max(1, int(round(top_scale * 2)))
    header_label = (
        f"POTHOLE DETECTED | {detection_id} | {confidence_pct:.1f}% ({severity} Priority)"
    )
    cv2.putText(
        canvas_img,
        header_label,
        (14, int(badge_h * 0.68)),
        font,
        top_scale,
        (80, 190, 255),
        top_thick,
        cv2.LINE_AA,
    )

    # Bottom metadata footer strip
    footer_h = max(56, int(ch * 0.13))
    footer = np.zeros((footer_h, cw, 3), dtype=np.uint8)
    footer[:] = (20, 27, 42)
    cv2.line(footer, (0, 0), (cw, 0), (11, 158, 245), 2)

    loc_ascii = _safe_ascii_overlay_text(road_location)
    loc_display = loc_ascii if len(loc_ascii) <= 78 else loc_ascii[:75] + "..."
    sub_scale = max(0.45, min(0.72, cw / 1250.0))
    cv2.putText(
        footer,
        f"Location: {loc_display}",
        (14, int(footer_h * 0.42)),
        font,
        sub_scale,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        footer,
        f"Recorded: {timestamp_str}",
        (14, int(footer_h * 0.80)),
        font,
        sub_scale * 0.92,
        (180, 192, 210),
        1,
        cv2.LINE_AA,
    )

    return np.vstack([canvas_img, footer])


def load_detections() -> list[dict]:
    with _STORAGE_LOCK:
        ensure_storage_dirs()
        if not os.path.exists(DETECTIONS_JSON):
            return []
        try:
            with open(DETECTIONS_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []


def _save_detections_list(records: list[dict]):
    with _STORAGE_LOCK:
        ensure_storage_dirs()
        json_tmp = f"{DETECTIONS_JSON}.tmp"
        with open(json_tmp, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        _atomic_replace(json_tmp, DETECTIONS_JSON)

        fieldnames = [
            "detection_id",
            "timestamp",
            "road_location",
            "severity",
            "notes",
            "label",
            "confidence_pct",
            "decision_score",
            "source_mode",
            "original_filename",
            "recorded_image",
            "annotated_image",
            "pdf_report",
            "txt_report",
        ]
        csv_tmp = f"{DETECTIONS_CSV}.tmp"
        with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow({k: rec.get(k, "") for k in fieldnames})
        _atomic_replace(csv_tmp, DETECTIONS_CSV)


def delete_detection_by_id(detection_id: str) -> bool:
    with _STORAGE_LOCK:
        records = load_detections()
        target = None
        remaining = []
        for rec in records:
            if rec.get("detection_id") == detection_id:
                target = rec
            else:
                remaining.append(rec)

        if target is None:
            return False

        file_candidates = [
            os.path.join(CAPTURED_IMAGES_DIR, os.path.basename(target.get("recorded_image", "")))
            if target.get("recorded_image")
            else "",
            os.path.join(CAPTURED_IMAGES_DIR, os.path.basename(target.get("annotated_image", "")))
            if target.get("annotated_image")
            else "",
            os.path.join(PDF_REPORTS_DIR, os.path.basename(target.get("pdf_report", "")))
            if target.get("pdf_report")
            else "",
            os.path.join(PDF_REPORTS_DIR, os.path.basename(target.get("txt_report", "")))
            if target.get("txt_report")
            else "",
        ]
        for path in file_candidates:
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

        _save_detections_list(remaining)
        generate_summary_pdf()
        return True


def _safe_pdf_text(value: str) -> str:
    """Convert Unicode text safely for built-in PDF core fonts (Latin-1)."""
    if value is None:
        return ""
    text = str(value)
    replacements = {
        "\u2013": "-",
        "\u2014": "--",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class ReportPDF(FPDF):
    def __init__(self, report_title: str = "Pothole Detection Report"):
        super().__init__()
        self.report_title = report_title
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        # Dark slate header banner
        self.set_fill_color(17, 24, 39)
        self.rect(0, 0, 210, 26, style="F")

        # Amber road accent bar
        self.set_fill_color(245, 158, 11)
        self.rect(0, 26, 210, 2, style="F")

        self.set_xy(12, 7)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 15)
        self.cell(0, 7, _safe_pdf_text(self.report_title), new_x="LMARGIN", new_y="NEXT")

        self.set_x(12)
        self.set_text_color(209, 213, 219)
        self.set_font("Helvetica", "", 8.5)
        self.cell(
            0,
            5,
            "Automated Road Surface Inspection & Pothole Reporting System",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(10)

    def footer(self):
        self.set_y(-13)
        self.set_draw_color(229, 231, 235)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_y(-11)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(107, 114, 128)
        self.cell(
            0,
            6,
            f"Generated by Pothole Detection System | Page {self.page_no()}/{{nb}}",
            align="C",
        )


def generate_single_detection_txt(record: dict, output_txt_path: str) -> str:
    lines = [
        "============================================================",
        "           POTHOLE INCIDENT INSPECTION REPORT               ",
        "============================================================",
        f"Detection ID       : {record.get('detection_id', '')}",
        f"Timestamp          : {record.get('timestamp', '')}",
        f"Detection Result   : {record.get('label', '')}",
        f"Estimated Priority : {record.get('severity', 'Moderate')}",
        f"Model Confidence   : {record.get('confidence_pct', 0):.2f}% (SVM Margin: {record.get('decision_score', 0)})",
        "------------------------------------------------------------",
        f"Road Location      : {record.get('road_location', '')}",
        f"Inspector Notes    : {record.get('notes') or 'N/A'}",
        "------------------------------------------------------------",
        f"Capture Source     : {record.get('source_mode', 'Image Upload')}",
        f"Original File      : {record.get('original_filename', '')}",
        f"Image Resolution   : {record.get('image_width', '?')} x {record.get('image_height', '?')} px",
        f"Recorded Image     : {record.get('recorded_image', '')}",
        f"Annotated Evidence : {record.get('annotated_image', '')}",
        f"PDF Report File    : {record.get('pdf_report', '')}",
        "------------------------------------------------------------",
        "Recommended Action : Dispatch road maintenance crew to inspect",
        "                     and repair surface defect at the location.",
        "============================================================",
        "",
    ]
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_txt_path


def generate_single_detection_pdf(record: dict, output_pdf_path: str) -> str:
    pdf = ReportPDF("Pothole Incident Inspection Report")
    pdf.alias_nb_pages()
    pdf.add_page()

    # Status Alert Banner
    pdf.set_fill_color(254, 242, 242)
    pdf.set_draw_color(220, 38, 38)
    pdf.set_line_width(0.5)
    y_banner = pdf.get_y()
    pdf.rect(12, y_banner, 186, 16, style="DF")

    pdf.set_xy(16, y_banner + 3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(185, 28, 28)
    pdf.cell(
        115,
        5,
        f"ALERT: {_safe_pdf_text(record['label'])} ({_safe_pdf_text(record.get('severity', 'Moderate'))} Priority)",
    )
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(55, 65, 81)
    pdf.cell(63, 5, f"ID: {_safe_pdf_text(record['detection_id'])}", align="R")

    pdf.set_xy(16, y_banner + 9)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(127, 29, 29)
    pdf.cell(
        0,
        5,
        f"Recorded on {_safe_pdf_text(record['timestamp'])}  |  Action Required: Road Maintenance Inspection",
    )

    pdf.set_y(y_banner + 22)

    # Section 1: Incident & Location Details
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(17, 24, 39)
    pdf.cell(0, 8, "1. Incident & Road Location Details", new_x="LMARGIN", new_y="NEXT")

    rows = [
        ("Detection ID", record.get("detection_id", "")),
        ("Date & Time", record.get("timestamp", "")),
        ("Road Location", record.get("road_location", "")),
        ("Estimated Priority", f"{record.get('severity', 'Moderate')} Priority"),
        ("Inspector Notes", record.get("notes") or "N/A"),
        ("Detection Result", record.get("label", "")),
        (
            "Model Confidence",
            f"{record.get('confidence_pct', 0):.2f}% (SVM Margin: {record.get('decision_score', 0)})",
        ),
        ("Capture Source", f"{record.get('source_mode', 'Image Upload')} ({record.get('original_filename', '')})"),
        ("Image Resolution", f"{record.get('image_width', '?')} x {record.get('image_height', '?')} px"),
        ("Recorded Evidence File", record.get("recorded_image", "")),
    ]

    pdf.set_line_width(0.2)
    pdf.set_draw_color(209, 213, 219)

    for idx, (field, val) in enumerate(rows):
        val_text = _safe_pdf_text(val) or " "
        if field in ("Road Location", "Detection Result"):
            pdf.set_font("Helvetica", "B", 9.5)
        else:
            pdf.set_font("Helvetica", "", 9.5)

        wrapped_lines = pdf.multi_cell(128, 5.2, val_text, dry_run=True, output="LINES")
        n_lines = max(1, len(wrapped_lines))
        row_h = max(8.2, n_lines * 5.2 + 3.0)

        if pdf.get_y() + row_h > 272:
            pdf.add_page()

        fill = idx % 2 == 0
        if fill:
            pdf.set_fill_color(249, 250, 251)
        else:
            pdf.set_fill_color(255, 255, 255)

        y_row = pdf.get_y()
        pdf.rect(12, y_row, 52, row_h, style="DF")
        pdf.rect(64, y_row, 134, row_h, style="DF")

        pdf.set_xy(15, y_row + 1.5)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(55, 65, 81)
        pdf.cell(48, 5.2, _safe_pdf_text(field))

        pdf.set_xy(67, y_row + 1.5)
        if field == "Road Location":
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(17, 24, 39)
        elif field == "Detection Result":
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(185, 28, 28)
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(31, 41, 55)

        pdf.multi_cell(128, 5.2, val_text)
        pdf.set_y(y_row + row_h)

    pdf.ln(6)

    # Section 2: Recorded Visual Evidence (prefer annotated image if available)
    evidence_file = record.get("annotated_image") or record.get("recorded_image", "")
    img_full_path = os.path.join(CAPTURED_IMAGES_DIR, evidence_file) if evidence_file else ""
    if not img_full_path or not os.path.isfile(img_full_path):
        rec_file = record.get("recorded_image", "")
        img_full_path = os.path.join(CAPTURED_IMAGES_DIR, rec_file) if rec_file else ""

    if img_full_path and os.path.isfile(img_full_path):
        ev_img = imread_unicode(img_full_path)
        if ev_img is not None:
            ih, iw = ev_img.shape[:2]
        else:
            iw = max(1, int(record.get("image_width", 640)))
            ih = max(1, int(record.get("image_height", 480)))

        max_w = 140.0
        max_h = 84.0
        scale = min(max_w / max(1, iw), max_h / max(1, ih))
        disp_w = iw * scale
        disp_h = ih * scale
        frame_h = disp_h + 10

        if pdf.get_y() + frame_h + 10 > 274:
            pdf.add_page()

        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(17, 24, 39)
        pdf.cell(0, 8, "2. Recorded Road Image Evidence", new_x="LMARGIN", new_y="NEXT")

        box_y = pdf.get_y()
        pdf.set_fill_color(249, 250, 251)
        pdf.set_draw_color(209, 213, 219)
        pdf.rect(12, box_y, 186, frame_h, style="DF")

        img_x = 12 + (186 - disp_w) / 2.0
        pdf.image(img_full_path, x=img_x, y=box_y + 5, w=disp_w, h=disp_h)
        pdf.set_y(box_y + frame_h + 4)

    pdf.output(output_pdf_path)
    return output_pdf_path


def generate_summary_pdf(output_pdf_path: str | None = None) -> str:
    with _STORAGE_LOCK:
        return _generate_summary_pdf_unlocked(output_pdf_path)


def _generate_summary_pdf_unlocked(output_pdf_path: str | None = None) -> str:
    ensure_storage_dirs()
    records = load_detections()
    if output_pdf_path is None:
        output_pdf_path = os.path.join(PDF_REPORTS_DIR, "pothole_summary_report.pdf")

    pdf = ReportPDF("Pothole Detections Summary Report")
    pdf.alias_nb_pages()
    pdf.add_page()

    now_str = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S")
    unique_locations = len(
        {
            r.get("road_location", "").strip().lower()
            for r in records
            if r.get("road_location")
        }
    )
    avg_conf = (
        sum(float(r.get("confidence_pct", 0.0)) for r in records) / len(records)
        if records
        else 0.0
    )

    # Summary KPI cards
    y_kpi = pdf.get_y()
    cards = [
        ("Total Potholes Recorded", str(len(records))),
        ("Distinct Road Locations", str(unique_locations)),
        ("Average Confidence", f"{avg_conf:.1f}%"),
    ]
    card_w = 59
    for i, (title, metric) in enumerate(cards):
        cx = 12 + i * (card_w + 4.5)
        pdf.set_fill_color(249, 250, 251)
        pdf.set_draw_color(209, 213, 219)
        pdf.rect(cx, y_kpi, card_w, 20, style="DF")

        pdf.set_xy(cx + 3, y_kpi + 3)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(107, 114, 128)
        pdf.cell(card_w - 6, 5, title)

        pdf.set_xy(cx + 3, y_kpi + 9.5)
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(17, 24, 39)
        pdf.cell(card_w - 6, 7, metric)

    pdf.set_y(y_kpi + 25)
    pdf.set_x(12)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(107, 114, 128)
    pdf.cell(0, 5, f"Summary compiled on: {now_str}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    if not records:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(75, 85, 99)
        pdf.cell(
            0,
            10,
            "No pothole detections have been recorded yet.",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.output(output_pdf_path)
        return output_pdf_path

    # Summary Table Header
    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(17, 24, 39)
    pdf.cell(0, 8, "Recorded Pothole Incidents Log", new_x="LMARGIN", new_y="NEXT")

    col_widths = [32, 34, 62, 18, 18, 22]
    headers = ["Detection ID", "Timestamp", "Road Location", "Priority", "Conf.", "Image"]

    def draw_table_header():
        pdf.set_x(12)
        pdf.set_fill_color(31, 41, 55)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 8)
        for w, h_text in zip(col_widths, headers):
            pdf.cell(w, 8, h_text, border=1, fill=True, align="C")
        pdf.ln()

    draw_table_header()

    for idx, rec in enumerate(reversed(records)):
        row_h = 18
        if pdf.get_y() + row_h > 272:
            pdf.add_page()
            draw_table_header()

        y_row = pdf.get_y()
        if idx % 2 == 0:
            pdf.set_fill_color(255, 255, 255)
        else:
            pdf.set_fill_color(249, 250, 251)

        pdf.set_draw_color(209, 213, 219)
        x_cur = 12
        for w in col_widths:
            pdf.rect(x_cur, y_row, w, row_h, style="DF")
            x_cur += w

        pdf.set_text_color(31, 41, 55)
        pdf.set_font("Helvetica", "B", 7.8)
        pdf.set_xy(13, y_row + 6)
        pdf.cell(
            col_widths[0] - 2, 5, _safe_pdf_text(rec.get("detection_id", "")), align="C"
        )

        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_xy(12 + col_widths[0] + 1, y_row + 6)
        pdf.cell(
            col_widths[1] - 2, 5, _safe_pdf_text(rec.get("timestamp", "")), align="C"
        )

        loc_str = " ".join(_safe_pdf_text(rec.get("road_location", "")).split())
        wrapped_loc = pdf.multi_cell(
            col_widths[2] - 4, 4.2, loc_str or " ", dry_run=True, output="LINES"
        )
        if len(wrapped_loc) > 3:
            clipped_third = wrapped_loc[2][: max(0, len(wrapped_loc[2]) - 3)] + "..."
            loc_render = "\n".join([wrapped_loc[0], wrapped_loc[1], clipped_third])
        else:
            loc_render = "\n".join(wrapped_loc) if wrapped_loc else ""
        pdf.set_xy(12 + col_widths[0] + col_widths[1] + 2, y_row + 2.5)
        pdf.multi_cell(col_widths[2] - 4, 4.2, loc_render)

        pdf.set_font("Helvetica", "B", 7.8)
        pdf.set_xy(12 + sum(col_widths[:3]) + 1, y_row + 6)
        pdf.cell(
            col_widths[3] - 2,
            5,
            _safe_pdf_text(rec.get("severity", "Moderate")),
            align="C",
        )

        pdf.set_font("Helvetica", "", 7.8)
        pdf.set_xy(12 + sum(col_widths[:4]) + 1, y_row + 6)
        pdf.cell(
            col_widths[4] - 2, 5, f"{rec.get('confidence_pct', 0):.1f}%", align="C"
        )

        rec_img_name = rec.get("recorded_image", "")
        img_path = os.path.join(CAPTURED_IMAGES_DIR, rec_img_name) if rec_img_name else ""
        if img_path and os.path.isfile(img_path):
            thumb_x = 12 + sum(col_widths[:5]) + 3
            pdf.image(img_path, x=thumb_x, y=y_row + 2, w=16, h=14)

        pdf.set_y(y_row + row_h)

    tmp_pdf = f"{output_pdf_path}.tmp"
    pdf.output(tmp_pdf)
    _atomic_replace(tmp_pdf, output_pdf_path)
    return output_pdf_path


def _dedupe_parts(parts: list[str]) -> list[str]:
    seen = set()
    out = []
    for p in parts:
        clean = (p or "").strip().strip(",")
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def reverse_geocode_coords(lat: float, lon: float) -> str | None:
    """
    Resolve GPS (latitude, longitude) into a human-readable street, area, and city name
    instead of raw numeric coordinates. Uses OpenStreetMap Nominatim (zoom=18 street level)
    with BigDataCloud as a fallback.
    """
    headers = {
        "User-Agent": "PotholeDetectionReportingSystem/2.0 (RoadInspectionLocalApp)",
        "Accept": "application/json",
        "Accept-Language": "en",
    }

    # 1. Primary: OpenStreetMap Nominatim (street-level address details)
    try:
        params = urllib.parse.urlencode(
            {
                "format": "jsonv2",
                "lat": f"{lat:.6f}",
                "lon": f"{lon:.6f}",
                "zoom": "18",
                "addressdetails": "1",
            }
        )
        req = urllib.request.Request(
            f"https://nominatim.openstreetmap.org/reverse?{params}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        addr = data.get("address") or {}
        road = (
            addr.get("road")
            or addr.get("highway")
            or addr.get("pedestrian")
            or addr.get("footway")
            or addr.get("path")
            or addr.get("amenity")
            or addr.get("building")
            or data.get("name")
            or ""
        )
        if addr.get("house_number") and road:
            road = f"{addr['house_number']} {road}"

        area = (
            addr.get("neighbourhood")
            or addr.get("suburb")
            or addr.get("quarter")
            or addr.get("residential")
            or addr.get("industrial")
            or addr.get("hamlet")
            or addr.get("village")
            or ""
        )
        city = (
            addr.get("city")
            or addr.get("town")
            or addr.get("municipality")
            or addr.get("city_district")
            or addr.get("state_district")
            or addr.get("county")
            or ""
        )
        state = addr.get("state") or ""

        parts = _dedupe_parts([road, area, city, state])
        if parts:
            return ", ".join(parts)
        if data.get("display_name"):
            short_parts = _dedupe_parts(data["display_name"].split(",")[:4])
            if short_parts:
                return ", ".join(short_parts)
    except Exception:
        pass

    # 2. Fallback: BigDataCloud free reverse geocoding API
    try:
        params = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.6f}",
                "longitude": f"{lon:.6f}",
                "localityLanguage": "en",
            }
        )
        req = urllib.request.Request(
            f"https://api.bigdatacloud.net/data/reverse-geocode-client?{params}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        parts = _dedupe_parts(
            [
                data.get("locality"),
                data.get("city"),
                data.get("principalSubdivision"),
                data.get("countryName"),
            ]
        )
        if parts:
            return ", ".join(parts)
    except Exception:
        pass

    return None


_COORD_PATTERN = re.compile(
    r"^\s*(?:gps\s*:\s*)?([+-]?\d{1,2}\.\d+)\s*,\s*([+-]?\d{1,3}\.\d+)\s*$",
    re.IGNORECASE,
)


def resolve_road_location_name(raw_location: str) -> str:
    """
    If raw_location is plain GPS coordinates (e.g. '18.5204, 73.8567' or 'GPS: 18.5204, 73.8567'),
    automatically resolve it to a human-readable road/place name when possible.
    """
    clean = (raw_location or "").strip()
    m = _COORD_PATTERN.match(clean)
    if m:
        try:
            lat, lon = float(m.group(1)), float(m.group(2))
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                resolved = reverse_geocode_coords(lat, lon)
                if resolved:
                    return resolved
        except ValueError:
            pass
    return clean


def _next_sequence_number(existing: list[dict], date_prefix: str) -> int:
    max_seq = len(existing)
    for rec in existing:
        did = str(rec.get("detection_id", ""))
        parts = did.split("-")
        if len(parts) == 3 and parts[1] == date_prefix and parts[2].isdigit():
            max_seq = max(max_seq, int(parts[2]))
    return max_seq + 1


def record_pothole_detection(
    img_bgr: np.ndarray,
    detection_info: dict,
    road_location: str,
    original_filename: str = "uploaded_image.jpg",
    notes: str = "",
    source_mode: str = "Image Upload",
) -> dict:
    """
    Executes the full post-detection pipeline whenever a pothole is detected:
    1. Accepts the road location provided by the user
    2. Records/saves both raw and annotated evidence images into records/images/
    3. Saves the detection result to records/detections.json & records/detections.csv
    4. Generates an individual PDF & TXT inspection report and updates the summary PDF
    """
    img_bgr = normalize_bgr_image(img_bgr)
    location_clean = resolve_road_location_name(road_location)
    if not location_clean:
        raise ValueError("Road location is required to record a pothole detection.")

    with _STORAGE_LOCK:
        ensure_storage_dirs()

        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        date_prefix = now.strftime("%Y%m%d")
        ts_compact = now.strftime("%Y%m%d_%H%M%S")
        ts_human = now.strftime("%Y-%m-%d %H:%M:%S")

        existing = load_detections()
        seq_num = _next_sequence_number(existing, date_prefix)
        detection_id = f"PH-{date_prefix}-{seq_num:04d}"

        conf_pct = float(detection_info.get("confidence_pct", 0.0))
        dec_score = float(detection_info.get("decision_score", 0.0))
        severity = detection_info.get("severity") or estimate_severity(conf_pct, dec_score)

        # 2. Record the image (raw frame + annotated evidence frame)
        image_filename = f"{detection_id}_{ts_compact}.jpg"
        image_save_path = os.path.join(CAPTURED_IMAGES_DIR, image_filename)
        ok = imwrite_unicode(image_save_path, img_bgr)
        if not ok:
            raise IOError(f"Failed to save recorded road image to {image_save_path}")

        annotated_filename = f"{detection_id}_{ts_compact}_annotated.jpg"
        annotated_save_path = os.path.join(CAPTURED_IMAGES_DIR, annotated_filename)
        annotated_bgr = create_annotated_evidence_image(
            img_bgr=img_bgr,
            detection_id=detection_id,
            road_location=location_clean,
            timestamp_str=ts_human,
            confidence_pct=conf_pct,
            severity=severity,
        )
        imwrite_unicode(annotated_save_path, annotated_bgr)

        pdf_filename = f"{detection_id}_report.pdf"
        pdf_save_path = os.path.join(PDF_REPORTS_DIR, pdf_filename)
        txt_filename = f"{detection_id}_report.txt"
        txt_save_path = os.path.join(PDF_REPORTS_DIR, txt_filename)

        h, w = img_bgr.shape[:2]
        record = {
            "detection_id": detection_id,
            "timestamp": ts_human,
            "road_location": location_clean,
            "severity": severity,
            "notes": notes.strip(),
            "label": detection_info.get("label", "POTHOLE DETECTED"),
            "prediction_code": int(detection_info.get("prediction_code", 1)),
            "confidence_pct": conf_pct,
            "decision_score": dec_score,
            "image_width": int(w),
            "image_height": int(h),
            "source_mode": source_mode,
            "original_filename": (
                os.path.basename(original_filename) if original_filename else "road_image.jpg"
            ),
            "recorded_image": image_filename,
            "annotated_image": annotated_filename,
            "pdf_report": pdf_filename,
            "txt_report": txt_filename,
        }

        # 4. Generate individual PDF + TXT reports
        generate_single_detection_pdf(record, pdf_save_path)
        generate_single_detection_txt(record, txt_save_path)

        # 3. Save detection result persistently (JSON + CSV)
        existing.append(record)
        _save_detections_list(existing)

        # Refresh master summary PDF report
        _generate_summary_pdf_unlocked()

        return record
