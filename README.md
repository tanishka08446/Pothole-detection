# Pothole Detection

A web application for inspecting road images and recording pothole detections. Upload a photo or capture a frame from your camera, review the prediction, and record the location and supporting evidence.

## Live application

**[Open Pothole Detection](https://pothole-detection-i2yh.onrender.com/)**

The app is hosted on Render. On the free plan, it can take a little while to respond after a period without traffic.

## Features

- Analyze road images in JPG, JPEG, PNG, BMP, or WEBP format.
- Capture an image using a connected camera in the browser.
- Ask for a road location when a pothole is detected.
- Save detection details and original/annotated image evidence.
- Generate individual inspection reports and a summary PDF.
- Export recorded detections as CSV or JSON.
- View, manage, and delete recorded detections from the dashboard.

## How to use

1. Open the [live application](https://pothole-detection-i2yh.onrender.com/).
2. Choose **Upload Road Image** or **Live Camera Capture**.
3. Select or capture a road image and review the result.
4. If a pothole is detected, enter its road location and any optional notes to save the record and generate reports.
5. Use the report links on the dashboard to view or download the generated files.

## Run locally

Python 3.12 is recommended. From the repository directory, create and activate a virtual environment, install the dependencies, and start Flask:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000). On Windows, `run_web_ui.bat` can also start the app when the project virtual environment has been created and dependencies installed.

## Model and training

The pre-trained model bundle, `pothole_model.pkl`, is included in the repository and is used by the web app. Training is optional.

To train a replacement model, place source images in class-named folders, for example:

```text
Neha Pothole and normal dataset/
├── Normal/
└── Pothole/
```

Create train, validation, and test splits (the default proportions are 70%, 15%, and 15%):

```bash
python split_dataset.py
```

Then train and save a new `pothole_model.pkl`:

```bash
python train.py
```

The training data folders are not included in this repository. Supply your own dataset before running these commands.

## Project files

| File or directory | Purpose |
| --- | --- |
| `app.py` | Flask web application and HTTP endpoints |
| `templates/index.html` | Browser interface for image and camera inspection |
| `features.py` | Image feature extraction used by the model |
| `report_service.py` | Detection, evidence storage, location lookup, and report generation |
| `pothole_model.pkl` | Pre-trained model bundle used for inference |
| `predict.py` | Command-line image and camera prediction utility |
| `split_dataset.py` | Splits a labeled source dataset into training, validation, and test sets |
| `train.py` | Trains and saves the model bundle |
| `requirements.txt` | Python dependencies |
| `render.yaml` | Render Blueprint configuration |
| `run_web_ui.bat` | Windows helper for starting the local web app |

## Deployment

The repository includes a Render Blueprint in `render.yaml`. To deploy it, create a Blueprint in Render and select this GitHub repository. Render will install the packages in `requirements.txt` and start the Flask app with Gunicorn.

The free Render instance can spin down when idle, so the first request afterward may be delayed. Its local filesystem is temporary: uploaded images and generated records may be lost when the service restarts or spins down. The public app currently has no sign-in, so its users and report endpoints are accessible to anyone with the URL. Avoid uploading sensitive images or personal information.

## Data and privacy

Detection records and generated reports are saved under the local `records/` directory at runtime. Dataset folders, virtual environments, Python cache files, and generated records are excluded from Git through `.gitignore`.

## License

No license has been specified for this repository. Contact the repository owner before reusing or redistributing the project.
