import argparse
import os

import cv2

from report_service import (
    CAPTURED_IMAGES_DIR,
    DETECTIONS_CSV,
    DETECTIONS_JSON,
    PDF_REPORTS_DIR,
    detect_pothole_from_array,
    detect_pothole_from_path,
    record_pothole_detection,
)


def prompt_and_record(
    img_bgr,
    result: dict,
    original_filename: str,
    source_mode: str = "CLI Image Scan",
    preset_location: str = "",
    preset_notes: str = "",
):
    """
    Whenever a pothole is detected:
    1. Asks for the road location (unless already provided via CLI flag).
    2. Records the raw & annotated evidence images.
    3. Saves the detection result to JSON & CSV.
    4. Generates an incident report (PDF & TXT) and updates the summary PDF.
    """
    road_location = preset_location.strip()
    try:
        while not road_location:
            road_location = input("1. Enter road location for this pothole: ").strip()
            if not road_location:
                print("   Road location is required when a pothole is detected.")

        notes = preset_notes.strip()
        if not preset_location and not notes:
            notes = input("   Optional inspector notes (press Enter to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled recording.")
        return None

    record = record_pothole_detection(
        img_bgr=img_bgr,
        detection_info=result,
        road_location=road_location,
        original_filename=original_filename,
        notes=notes,
        source_mode=source_mode,
    )

    print("\n============================================================")
    print("  POTHOLE RECORDED & INSPECTION REPORT GENERATED")
    print("============================================================")
    print(f"  Detection ID      : {record['detection_id']}")
    print(f"  Timestamp         : {record['timestamp']}")
    print(f"  Road Location     : {record['road_location']}")
    print(f"  Confidence        : {record['confidence_pct']:.1f}% ({record['severity']} Priority)")
    print(f"  Recorded Image    : {os.path.join(CAPTURED_IMAGES_DIR, record['recorded_image'])}")
    print(f"  Annotated Image   : {os.path.join(CAPTURED_IMAGES_DIR, record['annotated_image'])}")
    print(f"  Saved Results Log : {DETECTIONS_CSV}")
    print(f"                      {DETECTIONS_JSON}")
    print(f"  Incident Report   : {os.path.join(PDF_REPORTS_DIR, record['pdf_report'])}")
    print(f"                      {os.path.join(PDF_REPORTS_DIR, record['txt_report'])}")
    print(f"  Summary Report    : {os.path.join(PDF_REPORTS_DIR, 'pothole_summary_report.pdf')}")
    print("============================================================\n")
    return record


def run_image_mode(image_path: str, location: str = "", notes: str = ""):
    try:
        img_bgr, result = detect_pothole_from_path(image_path)
    except Exception as exc:
        raise SystemExit(f"Could not read or process image: {exc}")

    print(
        f"\nDetection Result: {result['label']} "
        f"({result['confidence_pct']:.1f}% confidence)"
    )

    if result["is_pothole"]:
        prompt_and_record(
            img_bgr=img_bgr,
            result=result,
            original_filename=os.path.basename(image_path),
            source_mode="CLI Image Scan",
            preset_location=location,
            preset_notes=notes,
        )
    else:
        print("Road surface appears normal. No pothole report required.")


def run_camera_mode(camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {camera_index}.")

    print("\nLive Camera Pothole Scanner started.")
    print("Controls: [SPACE] Capture & Analyze Frame | [Q / ESC] Quit\n")

    frame_idx = 0
    live_res = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to grab frame from camera.")
                break

            if live_res is None or frame_idx % 5 == 0:
                live_res = detect_pothole_from_array(frame)
            frame_idx += 1

            preview = frame.copy()
            banner_color = (38, 38, 220) if live_res["is_pothole"] else (80, 180, 40)
            status_text = (
                f"{live_res['label']} ({live_res['confidence_pct']:.1f}%) - Press SPACE to inspect"
            )
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 40), (18, 24, 39), -1)
            cv2.putText(
                preview,
                status_text,
                (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                banner_color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Pothole Detection - Live Camera", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32:  # SPACE
                snap_res = detect_pothole_from_array(frame)
                live_res = snap_res
                print(
                    f"\nCaptured Frame -> {snap_res['label']} "
                    f"({snap_res['confidence_pct']:.1f}% confidence)"
                )
                if snap_res["is_pothole"]:
                    prompt_and_record(
                        img_bgr=frame,
                        result=snap_res,
                        original_filename=f"camera_{camera_index}_capture.jpg",
                        source_mode="Live Camera Capture",
                    )
                else:
                    print("Captured frame shows a normal road. Continuing scan...\n")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Detect potholes from a road image or live camera, ask for road location, record evidence, and generate reports."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        help="Path to a road image file to analyze.",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Open live webcam feed to scan and record potholes.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index when using --camera (default: 0).",
    )
    parser.add_argument(
        "--location",
        default="",
        help="Optional road location (if omitted, the system prompts interactively when a pothole is detected).",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional inspector notes for the generated report.",
    )

    args = parser.parse_args()

    if args.camera:
        run_camera_mode(args.camera_index)
        return

    path = args.image_path
    if not path:
        user_entry = input(
            "Enter road image path (or type 'camera' for live webcam): "
        ).strip().strip('"')
        if user_entry.lower() == "camera":
            run_camera_mode(args.camera_index)
            return
        path = user_entry

    run_image_mode(path, location=args.location, notes=args.notes)


if __name__ == "__main__":
    main()
