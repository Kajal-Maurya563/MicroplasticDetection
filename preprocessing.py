# # # import os
# # # import numpy as np
# # # from PIL import Image

# # # def process_and_save(upload_path, out_folder, original_filename):
# # #     """
# # #     Minimal preprocessing for 32x32 model:
# # #     - Crops/resizes image to 32x32
# # #     - Returns as numpy array ready for prediction
# # #     """
# # #     try:
# # #         img = Image.open(upload_path)
# # #         # Crop or resize to 32x32
# # #         img = img.resize((32, 32))
# # #         arr = np.array(img, dtype=np.float32) / 255.0  # normalize
# # #         # Keep channel last for CNN input
# # #         if arr.ndim == 2:
# # #             arr = np.expand_dims(arr, axis=-1)
# # #         arr = np.expand_dims(arr, axis=0)  # batch dim
# # #         # save processed image (optional)
# # #         processed_path = os.path.join(out_folder, f"proc_{original_filename}")
# # #         img.save(processed_path)
# # #         return arr, processed_path, True, [os.path.basename(processed_path)]
# # #     except Exception as e:
# # #         print("Error in process_and_save:", e)
# # #         return None, None, False, []


# # import os
# # import numpy as np
# # from PIL import Image

# # def process_and_save(upload_path, out_folder, original_filename):
# #     """
# #     Updated preprocessing:
# #     - If image is already 32x32: no resize, no crop, no extra processing.
# #     - If not 32x32: resize to 32x32 (simple fallback).
# #     - Always normalize and return array.
# #     """

# #     try:
# #         img = Image.open(upload_path)
# #         w, h = img.size

# #         # -----------------------------
# #         # CASE 1: ALREADY 32x32
# #         # -----------------------------
# #         if w <= 32 and h <= 32:
# #             processed_path = upload_path  # no new file
# #             did_process = False
# #             arr = np.array(img, dtype=np.float32) / 255.0
# #         else:
# #             # ----------------------------------
# #             # CASE 2: NOT 32x32 → Resize to 32x32
# #             # ----------------------------------
# #             img = img.resize((32, 32))
# #             processed_path = os.path.join(out_folder, f"proc_{original_filename}")
# #             img.save(processed_path)
# #             did_process = True
# #             arr = np.array(img, dtype=np.float32) / 255.0

# #         # Ensure channel last
# #         if arr.ndim == 2:
# #             arr = np.expand_dims(arr, axis=-1)

# #         # Add batch dimension
# #         arr = np.expand_dims(arr, axis=0)

# #         return arr, processed_path, did_process, [os.path.basename(processed_path)]

# #     except Exception as e:
# #         print("Error in process_and_save:", e)
# #         return None, None, False, []


# import os
# import numpy as np
# from PIL import Image

# def process_and_save(upload_path, out_folder, original_filename):
#     """
#     Updated preprocessing:
#     - NO BLUR: uses Image.NEAREST when resizing
#     - If image is already 32x32 → no resize, no new processed file
#     - Only resize when needed
#     - Always returns (1,32,32,C) normalized array
#     """

#     try:
#         img = Image.open(upload_path)
#         w, h = img.size

#         # ----------------------------
#         # CASE 1: ALREADY 32x32 → NO RESIZE
#         # ----------------------------
#         if w <= 34 and h <= 34:
#             arr = np.array(img, dtype=np.float32) / 255.0
#             processed_path = upload_path
#             did_process = False

#         else:
#             # ----------------------------
#             # CASE 2: NOT 32x32 → RESIZE USING NEAREST (NO BLUR)
#             # ----------------------------
#             img = img.resize((32, 32), Image.NEAREST)
#             processed_path = os.path.join(out_folder, f"proc_{original_filename}")
#             img.save(processed_path)
#             arr = np.array(img, dtype=np.float32) / 255.0
#             did_process = True

#         # Handle grayscale/RGB
#         if arr.ndim == 2:
#             arr = np.expand_dims(arr, axis=-1)

#         arr = np.expand_dims(arr, axis=0)  # batch dimension

#         return arr, processed_path, did_process, [os.path.basename(processed_path)]

#     except Exception as e:
#         print("Error in process_and_save:", e)
#         return None, None, False, []


# preprocessing.py
import os
import uuid
import math
import cv2
import numpy as np
from PIL import Image

# Model input
TARGET_SIZE = (32, 32)   # training used 32x32
MIN_W = 152              # original threshold you used earlier (kept as high-size threshold)
MIN_H = 76               # but we will only require > TARGET for cropping; keep these as safety
# For your request: crop only when image > TARGET_SIZE (32x32)
# detection params
MIN_DETECT_AREA = 120    # filter tiny contours (tune if needed)
MARGIN = 6
MAX_CROPS = 40

# Augmentations to mirror training (deterministic set for inference)
# Training used RandomRotation(0.07) and RandomFlip("horizontal_and_vertical").
# We'll use rotations -7, 0, +7 degrees and flips: none, horiz, vert, both.
ROT_ANGLES = (-7, 0, 7)   # degrees
FLIP_MODES = (
    None,       # no flip
    "h",        # horizontal
    "v",        # vertical
    "hv"        # horizontal + vertical (equivalent to rotate 180, but include for consistency)
)

def _save_preview(img_gray_uint8, save_path):
    """Save a grayscale (uint8) image as PNG preview (RGB converted) so browsers show it correctly."""
    Image.fromarray(img_gray_uint8).convert("RGB").save(save_path, format="PNG")

def _pil_to_gray_np(pil_img):
    return np.array(pil_img.convert("L"))

def _expand_box(box, img_w, img_h, margin=MARGIN):
    x, y, w, h = box
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(img_w, x + w + margin)
    y1 = min(img_h, y + h + margin)
    return (x0, y0, x1 - x0, y1 - y0)

def _detect_boxes(gray):
    """Adaptive threshold + contours to find candidate boxes, no blurring applied."""
    # small gaussian blur commented out / removed per your no-blur requirement
    # use adaptive threshold - invert so objects become white
    th = cv2.adaptiveThreshold(gray, 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV,
                               11, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_DETECT_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, w, h))
    boxes = sorted(boxes, key=lambda b: b[2]*b[3], reverse=True)
    return boxes

def _center_square(gray):
    h, w = gray.shape[:2]
    s = min(h, w)
    cy, cx = h // 2, w // 2
    half = s // 2
    return gray[max(0, cy-half):min(h, cy+half), max(0, cx-half):min(w, cx+half)]

def _sliding_windows(gray, win_w, win_h, stride_ratio=0.5, max_boxes=MAX_CROPS):
    h, w = gray.shape[:2]
    stride_x = max(8, int(win_w * stride_ratio))
    stride_y = max(8, int(win_h * stride_ratio))
    boxes = []
    for y in range(0, max(1, h - win_h + 1), stride_y):
        for x in range(0, max(1, w - win_w + 1), stride_x):
            boxes.append((x, y, min(win_w, w - x), min(win_h, h - y)))
            if len(boxes) >= max_boxes:
                return boxes
    return boxes

def _resize_nearest(gray_arr, target=TARGET_SIZE):
    """Resize using nearest neighbor to avoid smoothing."""
    return cv2.resize(gray_arr, target, interpolation=cv2.INTER_NEAREST)

def _apply_flip(gray_arr, mode):
    if mode is None:
        return gray_arr
    if mode == "h":
        return cv2.flip(gray_arr, 1)
    if mode == "v":
        return cv2.flip(gray_arr, 0)
    if mode == "hv":
        return cv2.flip(gray_arr, -1)
    return gray_arr

def _apply_rotation(gray_arr, angle_deg):
    if angle_deg == 0:
        return gray_arr
    h, w = gray_arr.shape[:2]
    # rotate around center without cropping using warpAffine with same output size
    M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, 1.0)
    rotated = cv2.warpAffine(gray_arr, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def _augment_and_prepare(crop_gray):
    """
    Given a single gray crop (numpy 2D), produce deterministic augmented variants
    and convert each to model input (32,32,1) normalized float32.
    Returns: list of (arr_float32 (32,32,1), uint8_preview_array (32,32))
    """
    variants = []
    for angle in ROT_ANGLES:
        rotated = _apply_rotation(crop_gray, angle)
        for flip_mode in FLIP_MODES:
            flipped = _apply_flip(rotated, flip_mode)
            resized = _resize_nearest(flipped, TARGET_SIZE)
            # normalized float32
            arr = resized.astype("float32") / 255.0
            arr = np.expand_dims(arr, axis=-1)        # (32,32,1)
            variants.append((arr, resized.copy()))    # keep uint8 preview
    return variants

def secure_basename(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in (' ','.','_','-')).rstrip()

def process_and_save(upload_path: str, out_folder: str, original_filename: str):
    """
    Returns:
      - input_arr: numpy array of shape (N,32,32,1)
      - processed_path: path to a preview PNG (first processed variant)
      - did_process: bool whether crop/detection ran (True if cropping/resizing beyond 32x32)
      - crop_file_list: list of preview file basenames for every saved crop variant (first variant per crop)
    """
    os.makedirs(out_folder, exist_ok=True)
    base_safe = secure_basename(original_filename)
    unique = uuid.uuid4().hex[:8]

    # Read image as BGR then to gray (use cv2 for consistent behavior)
    img_bgr = cv2.imdecode(np.fromfile(upload_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        # fallback: PIL open
        pil = Image.open(upload_path)
        img_bgr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    # Convert to grayscale
    if img_bgr.ndim == 2:
        gray_full = img_bgr
    else:
        gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray_full.shape[:2]

    # If already exactly target -> do not crop (just augment variants)
    if (w, h) == TARGET_SIZE:
        did_process = False
        variants = _augment_and_prepare(gray_full)  # list of (arr, preview_uint8)
        arrs = [v[0] for v in variants]
        batch = np.stack(arrs, axis=0)  # (N,32,32,1)

        # Save preview for UI - first variant
        preview_fname = f"processed_{unique}_{base_safe}.png"
        preview_path = os.path.join(out_folder, preview_fname)
        preview_uint8 = variants[0][1]
        _save_preview(preview_uint8, preview_path)
        crop_file_list = [preview_fname]  # small image only
        return batch, preview_path, did_process, crop_file_list

    # If image smaller than target -> scale up nearest (no smoothing) and treat similar to exact target (but mark did_process=False)
    if w < TARGET_SIZE[0] or h < TARGET_SIZE[1]:
        did_process = False
        upscaled = _resize_nearest(gray_full, TARGET_SIZE)
        variants = _augment_and_prepare(upscaled)
        arrs = [v[0] for v in variants]
        batch = np.stack(arrs, axis=0)
        preview_fname = f"processed_{unique}_{base_safe}.png"
        preview_path = os.path.join(out_folder, preview_fname)
        _save_preview(variants[0][1], preview_path)
        crop_file_list = [preview_fname]
        return batch, preview_path, did_process, crop_file_list

    # Large image -> run detection + multi-crop
    boxes = _detect_boxes(gray_full)
    if not boxes:
        # fallback sliding windows (use target-size windows)
        boxes = _sliding_windows(gray_full, win_w=TARGET_SIZE[0], win_h=TARGET_SIZE[1], stride_ratio=0.5, max_boxes=MAX_CROPS)

    crops_variants = []    # list of dicts: { 'preview_name':..., 'variants': [arr, ...] }

    for i, b in enumerate(boxes):
        if i >= MAX_CROPS:
            break
        bx = _expand_box(b, w, h)
        x, y, bw, bh = bx
        crop = gray_full[y:y+bh, x:x+bw]
        if crop.size == 0 or bw < 8 or bh < 8:
            continue

        # Prepare augmented variants for this crop
        variants = _augment_and_prepare(crop)  # list of (arr, preview_uint8)
        if not variants:
            continue

        # Save preview for this crop (first variant) as separate file
        preview_fname = f"processed_{unique}_crop{i}_{base_safe}.png"
        preview_path = os.path.join(out_folder, preview_fname)
        _save_preview(variants[0][1], preview_path)
        crops_variants.append({
            "preview": preview_fname,
            "variants": [v[0] for v in variants]
        })

    if len(crops_variants) == 0:
        # fallback to center crop
        center = _center_square(gray_full)
        resized = _resize_nearest(center, TARGET_SIZE)
        variants = _augment_and_prepare(resized)
        arrs = [v[0] for v in variants]
        batch = np.stack(arrs, axis=0)
        preview_fname = f"processed_{unique}_{base_safe}.png"
        preview_path = os.path.join(out_folder, preview_fname)
        _save_preview(variants[0][1], preview_path)
        return batch, preview_path, True, [preview_fname]

    # Build batch array (all variants for every crop)
    all_arrs = []
    crop_file_list = []
    for cvt in crops_variants:
        crop_file_list.append(cvt["preview"])
        for a in cvt["variants"]:
            all_arrs.append(a)

    batch = np.stack(all_arrs, axis=0)  # (N,32,32,1)
    # save the first crop preview as main processed_path
    main_preview = os.path.join(out_folder, crops_variants[0]["preview"])
    return batch, main_preview, True, crop_file_list
