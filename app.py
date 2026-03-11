import os
import json
import uuid
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)

# In-memory store for style profiles (in production use a database)
style_profiles = {}

# ── Helpers ───────────────────────────────────────────────────────────────────

def base64_to_image(b64_string):
    """Convert base64 string to PIL Image."""
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")

def image_to_base64(pil_image, quality=90):
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=quality)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

def resize_for_analysis(img, max_size=256):
    """Resize image for faster processing while keeping aspect ratio."""
    ratio = min(max_size / img.width, max_size / img.height)
    if ratio < 1:
        new_size = (int(img.width * ratio), int(img.height * ratio))
        return img.resize(new_size, Image.LANCZOS)
    return img

def compute_lut_from_pairs(before_imgs, after_imgs, lut_size=64):
    """
    Compute a 3D colour lookup table from before/after image pairs.
    This is the core style learning algorithm.
    
    For each colour in the LUT grid, we find similar pixels in the
    before images and average what they became in the after images.
    """
    # Build a mapping of before -> after colours across all pairs
    before_pixels = []
    after_pixels = []

    for before_img, after_img in zip(before_imgs, after_imgs):
        # Resize both to same size for pixel comparison
        size = (128, 128)
        b = np.array(before_img.resize(size, Image.LANCZOS)).reshape(-1, 3).astype(np.float32) / 255.0
        a = np.array(after_img.resize(size, Image.LANCZOS)).reshape(-1, 3).astype(np.float32) / 255.0
        before_pixels.append(b)
        after_pixels.append(a)

    before_pixels = np.concatenate(before_pixels, axis=0)
    after_pixels = np.concatenate(after_pixels, axis=0)

    # Build LUT grid
    lut = np.zeros((lut_size, lut_size, lut_size, 3), dtype=np.float32)
    counts = np.zeros((lut_size, lut_size, lut_size), dtype=np.float32)

    # Quantise before pixels to LUT grid positions
    grid_coords = (before_pixels * (lut_size - 1)).astype(np.int32)
    grid_coords = np.clip(grid_coords, 0, lut_size - 1)

    # Accumulate after colours at each grid position
    for i in range(len(before_pixels)):
        r, g, b = grid_coords[i]
        lut[r, g, b] += after_pixels[i]
        counts[r, g, b] += 1

    # Average where we have data
    mask = counts > 0
    for c in range(3):
        lut[:, :, :, c][mask] /= counts[mask]

    # Fill empty grid cells by interpolating from neighbours
    lut = fill_empty_lut_cells(lut, counts)

    return lut.tolist()

def fill_empty_lut_cells(lut, counts):
    """Fill LUT cells with no data using identity + neighbour interpolation."""
    lut_size = lut.shape[0]
    
    # Start with identity LUT for empty cells
    for r in range(lut_size):
        for g in range(lut_size):
            for b in range(lut_size):
                if counts[r, g, b] == 0:
                    lut[r, g, b] = [r / (lut_size - 1), g / (lut_size - 1), b / (lut_size - 1)]
    
    # Simple smoothing pass to blend filled and unfilled regions
    from scipy.ndimage import uniform_filter
    try:
        for c in range(3):
            lut[:, :, :, c] = uniform_filter(lut[:, :, :, c], size=3)
    except ImportError:
        pass  # scipy not available, use raw LUT
    
    return lut

def apply_lut_to_image(pil_image, lut, lut_size=64):
    """Apply a 3D LUT to a PIL image."""
    img_array = np.array(pil_image).astype(np.float32) / 255.0
    h, w, _ = img_array.shape
    result = np.zeros_like(img_array)

    lut_array = np.array(lut, dtype=np.float32)

    # Vectorised LUT lookup with trilinear interpolation
    coords = img_array * (lut_size - 1)
    coords_floor = np.floor(coords).astype(np.int32)
    coords_ceil = np.ceil(coords).astype(np.int32)
    coords_floor = np.clip(coords_floor, 0, lut_size - 1)
    coords_ceil = np.clip(coords_ceil, 0, lut_size - 1)
    frac = coords - coords_floor

    pixels = img_array.reshape(-1, 3)
    coords_f = coords_floor.reshape(-1, 3)
    coords_c = coords_ceil.reshape(-1, 3)
    frac_r = frac.reshape(-1, 3)

    # Trilinear interpolation
    c000 = lut_array[coords_f[:,0], coords_f[:,1], coords_f[:,2]]
    c100 = lut_array[coords_c[:,0], coords_f[:,1], coords_f[:,2]]
    c010 = lut_array[coords_f[:,0], coords_c[:,1], coords_f[:,2]]
    c110 = lut_array[coords_c[:,0], coords_c[:,1], coords_f[:,2]]
    c001 = lut_array[coords_f[:,0], coords_f[:,1], coords_c[:,2]]
    c101 = lut_array[coords_c[:,0], coords_f[:,1], coords_c[:,2]]
    c011 = lut_array[coords_f[:,0], coords_c[:,1], coords_c[:,2]]
    c111 = lut_array[coords_c[:,0], coords_c[:,1], coords_c[:,2]]

    fr, fg, fb = frac_r[:,0:1], frac_r[:,1:2], frac_r[:,2:3]
    result_pixels = (
        c000 * (1-fr) * (1-fg) * (1-fb) +
        c100 * fr     * (1-fg) * (1-fb) +
        c010 * (1-fr) * fg     * (1-fb) +
        c110 * fr     * fg     * (1-fb) +
        c001 * (1-fr) * (1-fg) * fb     +
        c101 * fr     * (1-fg) * fb     +
        c011 * (1-fr) * fg     * fb     +
        c111 * fr     * fg     * fb
    )

    result = np.clip(result_pixels, 0, 1).reshape(h, w, 3)
    return Image.fromarray((result * 255).astype(np.uint8))

def compute_style_stats(before_imgs, after_imgs):
    """Compute human-readable style statistics from before/after pairs."""
    brightness_deltas = []
    contrast_deltas = []
    saturation_deltas = []
    warmth_deltas = []

    for before, after in zip(before_imgs, after_imgs):
        b_arr = np.array(before.resize((64, 64))).astype(np.float32)
        a_arr = np.array(after.resize((64, 64))).astype(np.float32)

        # Brightness (luminance)
        b_lum = 0.299*b_arr[:,:,0] + 0.587*b_arr[:,:,1] + 0.114*b_arr[:,:,2]
        a_lum = 0.299*a_arr[:,:,0] + 0.587*a_arr[:,:,1] + 0.114*a_arr[:,:,2]
        brightness_deltas.append(float(np.mean(a_lum) - np.mean(b_lum)))

        # Contrast (std dev of luminance)
        contrast_deltas.append(float(np.std(a_lum) - np.std(b_lum)))

        # Saturation (distance from grey)
        b_sat = np.std(b_arr, axis=2).mean()
        a_sat = np.std(a_arr, axis=2).mean()
        saturation_deltas.append(float(a_sat - b_sat))

        # Warmth (red - blue channel delta)
        b_warmth = np.mean(b_arr[:,:,0]) - np.mean(b_arr[:,:,2])
        a_warmth = np.mean(a_arr[:,:,0]) - np.mean(a_arr[:,:,2])
        warmth_deltas.append(float(a_warmth - b_warmth))

    return {
        "brightness": round(float(np.mean(brightness_deltas)), 2),
        "contrast": round(float(np.mean(contrast_deltas)), 2),
        "saturation": round(float(np.mean(saturation_deltas)), 2),
        "warmth": round(float(np.mean(warmth_deltas)), 2),
    }

def generate_style_name(stats):
    """Generate a descriptive style name from stats."""
    warm = stats["warmth"] > 5
    cool = stats["warmth"] < -5
    bright = stats["brightness"] > 8
    dark = stats["brightness"] < -8
    saturated = stats["saturation"] > 5
    desaturated = stats["saturation"] < -5
    contrasty = stats["contrast"] > 5

    if warm and bright: return "Golden Glow"
    if warm and dark: return "Amber Dusk"
    if cool and contrasty: return "Cinematic Blue"
    if cool and desaturated: return "Nordic Mist"
    if bright and desaturated: return "Airy Soft"
    if dark and contrasty: return "Moody Film"
    if saturated and bright: return "Vivid Pop"
    if warm and saturated: return "Rich Earth"
    return "Signature Edit"

def generate_traits(stats):
    """Generate human-readable trait descriptions."""
    traits = []

    if abs(stats["brightness"]) > 3:
        direction = "lifted" if stats["brightness"] > 0 else "pulled down"
        traits.append(f"Exposure {direction} by {abs(stats['brightness']):.0f} points on average")
    else:
        traits.append("Exposure kept close to natural")

    if stats["warmth"] > 5:
        traits.append(f"Warm colour grade — strong red/orange push in highlights")
    elif stats["warmth"] < -5:
        traits.append(f"Cool colour grade — blue/teal shift across midtones")
    else:
        traits.append("Neutral white balance — minimal warmth adjustment")

    if stats["saturation"] > 5:
        traits.append("Colours boosted — vibrant, punchy skin tones and backgrounds")
    elif stats["saturation"] < -5:
        traits.append("Colours muted — desaturated, filmic look with soft skin tones")
    else:
        traits.append("Natural saturation — colours preserved close to original")

    return traits

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({ "status": "ok", "service": "LENS AI Style API" })

@app.route("/learn", methods=["POST"])
def learn_style():
    """
    Learn a photographer's style from before/after image pairs.
    Expects JSON: { "pairs": [{ "before": "base64...", "after": "base64..." }] }
    Returns: { "profile_id": "...", "style_name": "...", "traits": [...], "stats": {...} }
    """
    try:
        data = request.get_json()
        pairs = data.get("pairs", [])

        if len(pairs) < 1:
            return jsonify({ "error": "At least 1 before/after pair required" }), 400

        if len(pairs) > 20:
            pairs = pairs[:20]  # Cap at 20 pairs

        # Decode images
        before_imgs = []
        after_imgs = []
        for pair in pairs:
            before_imgs.append(base64_to_image(pair["before"]))
            after_imgs.append(base64_to_image(pair["after"]))

        # Resize for analysis
        before_small = [resize_for_analysis(img) for img in before_imgs]
        after_small = [resize_for_analysis(img) for img in after_imgs]

        # Compute style stats (fast)
        stats = compute_style_stats(before_small, after_small)

        # Compute LUT (the real style model)
        lut = compute_lut_from_pairs(before_small, after_small, lut_size=32)

        # Generate profile metadata
        style_name = generate_style_name(stats)
        traits = generate_traits(stats)
        profile_id = str(uuid.uuid4())

        # Store profile
        style_profiles[profile_id] = {
            "lut": lut,
            "stats": stats,
            "style_name": style_name,
            "traits": traits,
            "pair_count": len(pairs),
        }

        return jsonify({
            "profile_id": profile_id,
            "style_name": style_name,
            "traits": traits,
            "stats": stats,
            "pair_count": len(pairs),
        })

    except Exception as e:
        return jsonify({ "error": str(e) }), 500


@app.route("/apply", methods=["POST"])
def apply_style():
    """
    Apply a learned style profile to a new image.
    Expects JSON: { "profile_id": "...", "image": "base64..." }
    Returns: { "edited": "base64..." }
    """
    try:
        data = request.get_json()
        profile_id = data.get("profile_id")
        image_b64 = data.get("image")

        if not profile_id or profile_id not in style_profiles:
            return jsonify({ "error": "Style profile not found" }), 404

        if not image_b64:
            return jsonify({ "error": "No image provided" }), 400

        profile = style_profiles[profile_id]
        lut = profile["lut"]

        # Decode and process image
        img = base64_to_image(image_b64)

        # Resize large images for performance (max 1200px)
        max_dim = 1200
        if img.width > max_dim or img.height > max_dim:
            ratio = min(max_dim / img.width, max_dim / img.height)
            img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)

        # Apply the LUT
        edited = apply_lut_to_image(img, lut, lut_size=32)
        edited_b64 = image_to_base64(edited)

        return jsonify({ "edited": edited_b64 })

    except Exception as e:
        return jsonify({ "error": str(e) }), 500


@app.route("/apply-batch", methods=["POST"])
def apply_style_batch():
    """
    Apply a style to multiple images at once.
    Expects JSON: { "profile_id": "...", "images": ["base64...", ...] }
    Returns: { "edited": ["base64...", ...] }
    """
    try:
        data = request.get_json()
        profile_id = data.get("profile_id")
        images = data.get("images", [])

        if not profile_id or profile_id not in style_profiles:
            return jsonify({ "error": "Style profile not found" }), 404

        if not images:
            return jsonify({ "error": "No images provided" }), 400

        profile = style_profiles[profile_id]
        lut = profile["lut"]

        edited_images = []
        for image_b64 in images[:50]:  # Cap at 50
            img = base64_to_image(image_b64)
            max_dim = 1200
            if img.width > max_dim or img.height > max_dim:
                ratio = min(max_dim / img.width, max_dim / img.height)
                img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
            edited = apply_lut_to_image(img, lut, lut_size=32)
            edited_images.append(image_to_base64(edited))

        return jsonify({ "edited": edited_images })

    except Exception as e:
        return jsonify({ "error": str(e) }), 500


@app.route("/profile/<profile_id>", methods=["GET"])
def get_profile(profile_id):
    """Get style profile metadata."""
    if profile_id not in style_profiles:
        return jsonify({ "error": "Profile not found" }), 404
    profile = style_profiles[profile_id]
    return jsonify({
        "profile_id": profile_id,
        "style_name": profile["style_name"],
        "traits": profile["traits"],
        "stats": profile["stats"],
        "pair_count": profile["pair_count"],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
