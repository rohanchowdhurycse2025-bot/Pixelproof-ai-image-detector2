# PixelProof — AI Image Detector

A full-stack Flask website for estimating whether an image is AI-generated or a real photograph.

## Features
- Responsive upload dashboard with drag-and-drop and image preview
- JPG, JPEG, PNG and WEBP support; 12 MB upload limit
- Pretrained image-classification model inference on the backend
- AI and real probability display, with an inconclusive band
- SQLite scan history and clear-history endpoint
- JSON API: `/api/detect`, `/api/history`, `/api/health`
- Uploaded image bytes are processed in memory and are not saved to disk

## Requirements
- Python 3.10 or newer recommended
- Internet connection for the first model download
- 4 GB+ RAM recommended; CPU works but can be slow. A supported NVIDIA GPU can accelerate inference.

## Run on Windows
1. Extract the ZIP.
2. Open the extracted folder in VS Code or Command Prompt.
3. Create and activate a virtual environment:

   ```bat
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the website:

   ```bat
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser.

The first analysis downloads the model weights and may take several minutes. Later runs use the local model cache.

## Run on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

## Model
Default model: `Imagers/imager-1-pro` on Hugging Face. It is an image classifier. You can change the model ID using the `MODEL_ID` environment variable, but the backend expects labels that clearly identify AI/synthetic/generated and real/photo/authentic classes.

Windows PowerShell:
```powershell
$env:MODEL_ID="Imagers/imager-1-pro"
python app.py
```

## API
### POST `/api/detect`
Multipart form field: `image`

Example:
```bash
curl -X POST -F "image=@sample.jpg" http://127.0.0.1:5000/api/detect
```

### GET `/api/history`
Returns the latest 30 scans.

### DELETE `/api/history`
Clears scan history.

### GET `/api/health`
Returns backend/model status.

## Important limitations
This is an estimate, not proof of provenance. Detection performance depends on the model's training data and can change with generators, editing, resizing, screenshots and compression. Do not use the score as the sole basis for legal, academic, employment, moderation or other high-stakes decisions. Validate the chosen model on representative images before public deployment.

## Before public deployment
Use HTTPS, set upload/rate limits at the reverse proxy, add authentication if history should be private, configure production WSGI (for example Gunicorn), and review the model and dependency licences. Do not use Flask's development server as a production server.
