# LENS AI — Style API

A Flask API that learns a photographer's editing style from before/after image pairs and applies it to new photos using 3D colour lookup tables (LUTs).

## Endpoints

### `GET /`
Health check.

### `POST /learn`
Learn a style from before/after pairs.
```json
{
  "pairs": [
    { "before": "base64...", "after": "base64..." }
  ]
}
```
Returns:
```json
{
  "profile_id": "uuid",
  "style_name": "Golden Glow",
  "traits": ["Exposure lifted...", "Warm colour grade...", "..."],
  "stats": { "brightness": 12.4, "contrast": 3.1, "saturation": 5.2, "warmth": 8.7 },
  "pair_count": 5
}
```

### `POST /apply`
Apply a style to a single image.
```json
{ "profile_id": "uuid", "image": "base64..." }
```

### `POST /apply-batch`
Apply a style to multiple images.
```json
{ "profile_id": "uuid", "images": ["base64...", "base64..."] }
```

## Local Development

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
python app.py
```

API runs at `http://localhost:5000`

## Deploy to Railway

1. Push to GitHub
2. Connect repo in Railway
3. Railway auto-detects Python + Procfile
4. Done
