# Pothole-detection

A Flask web app that detects potholes in road images and generates incident reports.

The runtime project includes the Flask app, `templates/index.html`, the feature and report modules, and `pothole_model.pkl`. Training datasets, local virtual environments, and generated records are excluded from Git.

## Live app`r`n`r`n[Open Pothole Detection](https://pothole-detection-i2yh.onrender.com/)`r`n`r`n## Render deployment

The `render.yaml` Blueprint configures a free Python web service. To deploy, create a new Blueprint in Render from this GitHub repository and apply the `pothole-detection` service. Render builds and hosts the app at the live URL above.

The free service may sleep after 15 minutes without traffic, and files written to its local filesystem are temporary. The app has no sign-in, so anyone with the public URL can use it and access its report endpoints.
