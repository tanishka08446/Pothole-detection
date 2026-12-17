# Pothole Detection

A Flask web app that detects potholes in road images and generates incident reports.

The runtime project includes the Flask app, `templates/index.html`, the feature and report modules, and `pothole_model.pkl`. Training datasets, local virtual environments, and generated records are excluded from Git.

## Render deployment

The `render.yaml` Blueprint configures a free Python web service. To deploy, create a new Blueprint in Render from this GitHub repository and apply the `pothole-detection` service. Render will build the app and provide an `onrender.com` URL.

The free service may sleep after 15 minutes without traffic, and files written to its local filesystem are temporary. The app has no sign-in, so anyone with the public URL can use it and access its report endpoints.
