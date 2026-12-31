# Deployment Guide (GitHub + Streamlit Community Cloud)

This project is pre-built so **Streamlit Community Cloud does NOT need `data/raw/sensor.csv`**. The compressed processed dataset (`22.192 MB`), trained model, and evaluation outputs are already committed in the repository.

## Step 1: Create a GitHub Repository and Push
1. Sign in to GitHub (`https://github.com`) and click **New repository** (e.g., `workshop-failure-forecaster-ml10`). Keep it **Public** (or Private if using Streamlit Cloud Pro) and do **not** initialize with a README.
2. Open a terminal in this project folder and run:
   ```bash
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
   git branch -M main
   git push -u origin main
   ```
3. Confirm `data/raw/` was **not** pushed (it is ignored in `.gitignore`).

## Step 2: Deploy on Streamlit Community Cloud
1. Go to `https://share.streamlit.io` and sign in with your GitHub account.
2. Click **Create app** (or **New app**).
3. Choose:
   - **Repository:** `<YOUR_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings -> Python version:** `3.11` (or `3.12` / `3.13` / `3.14` — tested on Python `3.14.4`).
4. Click **Deploy!**
5. Wait 1–2 minutes for packages from `requirements.txt` to install. Your app will open live at `https://<your-app>.streamlit.app` with all 7 pages working immediately.
