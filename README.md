# Pothole Detection

A Flask web app that detects potholes in road images and generates incident reports.

## Run locally

Use Python 3.12.10, install the dependencies, then start the app:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Publish on Render

The repository includes `render.yaml` for a free Render web service. In Render, create a new Blueprint from this GitHub repository and apply the `pothole-detection` service. Render will build the app and provide an `onrender.com` URL.

The free instance may take about a minute to wake after 15 minutes without traffic. Its filesystem is temporary, so uploaded images and generated reports do not persist through restarts or sleep. The app currently has no sign-in, so anyone with its public URL can use it and access the report endpoints.