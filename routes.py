# import os
# import uuid
# import numpy as np
# from flask import Blueprint, render_template, request, redirect, url_for
# from werkzeug.utils import secure_filename
# from preprocessing import process_and_save
# from PIL import Image
# import tensorflow as tf
# import pickle
# import joblib

# routes_blueprint = Blueprint('routes', __name__)

# ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'webp'}

# def allowed_file(filename):
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# # Paths
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_DIR = os.path.join(BASE_DIR, "model")
# UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")
# os.makedirs(UPLOADS_DIR, exist_ok=True)

# # Models (32x32)
# CNN_MODEL_PATH = os.path.join(MODEL_DIR, "best_cnn.keras")
# SVM_MODEL_PATH = os.path.join(MODEL_DIR, "svm_rbf.pkl")
# SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")  # optional

# # Load CNN
# model = None
# model_load_error = None
# if os.path.exists(CNN_MODEL_PATH):
#     try:
#         model = tf.keras.models.load_model(CNN_MODEL_PATH)
#         print("Loaded CNN model:", CNN_MODEL_PATH)
#     except Exception as e:
#         model = None
#         model_load_error = f"Failed to load CNN model at {CNN_MODEL_PATH}: {e}"
#         print(model_load_error)
# else:
#     model_load_error = f"CNN model not found at {CNN_MODEL_PATH}"
#     print(model_load_error)

# # Feature extractor (deep_feat)
# feature_extractor = None
# if model:
#     try:
#         feature_extractor = tf.keras.Model(
#             inputs=model.input,
#             outputs=model.get_layer("deep_feat").output
#         )
#         print("Feature extractor ready (deep_feat)")
#     except Exception as e:
#         feature_extractor = None
#         print("Feature extractor error:", e)

# # Load SVM
# svm = None
# svm_load_error = None
# if os.path.exists(SVM_MODEL_PATH):
#     try:
#         with open(SVM_MODEL_PATH, "rb") as f:
#             svm = pickle.load(f)
#         print("Loaded SVM:", SVM_MODEL_PATH)
#     except Exception as e:
#         svm = None
#         svm_load_error = f"Failed to load SVM at {SVM_MODEL_PATH}: {e}"
#         print(svm_load_error)
# else:
#     svm_load_error = f"SVM file not found at {SVM_MODEL_PATH}"
#     print(svm_load_error)

# # Optional scaler
# scaler = None
# if os.path.exists(SCALER_PATH):
#     try:
#         scaler = joblib.load(SCALER_PATH)
#         print("Loaded scaler:", SCALER_PATH)
#     except Exception as e:
#         print("Scaler load failed:", e)

# # ------------------------
# # Routes
# # ------------------------
# @routes_blueprint.route('/')
# def index():
#     return render_template('index.html')

# @routes_blueprint.route('/architecture')
# def architecture():
#     return render_template('architecture.html')

# @routes_blueprint.route('/predict', methods=['POST'])
# def predict():
#     if 'file' not in request.files:
#         return redirect(url_for('routes.index'))

#     file = request.files['file']
#     if file.filename == '':
#         return redirect(url_for('routes.index'))

#     if file and allowed_file(file.filename):

#         original_filename = secure_filename(file.filename)
#         unique_prefix = uuid.uuid4().hex[:8]
#         filename = f"{unique_prefix}_{original_filename}"
#         upload_path = os.path.join(UPLOADS_DIR, filename)
#         file.save(upload_path)

#         # ----- PREPROCESS (NO BLUR) -----
#         input_arr, processed_path, did_process, crop_file_list = process_and_save(
#             upload_path=upload_path,
#             out_folder=UPLOADS_DIR,
#             original_filename=filename
#         )

#         if input_arr is None:
#             return render_template(
#                 'result.html',
#                 image_url=url_for('static', filename=f'uploads/{filename}'),
#                 processed_image_url="",
#                 result="Preprocessing failed.",
#                 uploaded_filename=filename,
#                 did_process=False,
#                 model_load_error=model_load_error,
#                 svm_load_error=svm_load_error,
#                 per_crop_probs=[]
#             )

#         # Prediction logic
#         result_text = "Prediction failed."
#         per_crop_probs = []
#         final_score = None

#         try:
#             if svm and feature_extractor:

#                 feats = feature_extractor.predict(input_arr, verbose=0)
#                 feats_2d = feats.reshape(feats.shape[0], -1)

#                 probs = []
#                 for i in range(feats_2d.shape[0]):
#                     try:
#                         p = svm.predict_proba([feats_2d[i]])[0][1]
#                     except Exception:
#                         try:
#                             score = svm.decision_function([feats_2d[i]])[0]
#                             p = 1 / (1 + np.exp(-score))
#                         except Exception:
#                             p = 0.5
#                     probs.append(float(p))

#                 per_crop_probs = probs

#                 combined = feats_2d.mean(axis=0).reshape(1, -1)

#                 if scaler:
#                     try:
#                         combined = scaler.transform(combined)
#                     except:
#                         pass

#                 try:
#                     final_prob = svm.predict_proba(combined)[0][1]
#                 except:
#                     try:
#                         s = svm.decision_function(combined)[0]
#                         final_prob = 1 / (1 + np.exp(-s))
#                     except:
#                         final_prob = 0.5

#                 final_score = float(final_prob)
#                 if final_score >= 0.5:
#                     result_text = f"Microplastic detected ({final_score*100:.2f}% confidence) [CNN+SVM]"
#                 else:
#                     result_text = f"Non-Microplastic ({(1-final_score)*100:.2f}% confidence) [CNN+SVM]"

#             else:
#                 if model:
#                     preds = model.predict(input_arr, verbose=0).reshape(-1)
#                     p = float(preds.mean())
#                     final_score = p

#                     if p >= 0.5:
#                         result_text = f"Microplastic detected ({p*100:.2f}% confidence) [CNN only]"
#                     else:
#                         result_text = f"Non-Microplastic ({(1-p)*100:.2f}% confidence) [CNN only]"

#                     per_crop_probs = preds.tolist()

#                 else:
#                     result_text = "No model available."

#         except Exception as e:
#             print("Prediction error:", e)
#             result_text = "Prediction failed. See server logs."

#         # Correct processed image path
#         image_url = url_for('static', filename=f'uploads/{filename}')
#         if did_process:
#             processed_image_url = url_for('static', filename=f'uploads/{os.path.basename(processed_path)}')
#         else:
#             processed_image_url = image_url

#         return render_template(
#             'result.html',
#             image_url=image_url,
#             processed_image_url=processed_image_url,
#             result=result_text,
#             uploaded_filename=filename,
#             did_process=did_process,
#             model_load_error=model_load_error,
#             svm_load_error=svm_load_error,
#             per_crop_probs=per_crop_probs,
#             final_score=final_score
#         )

#     return redirect(url_for('routes.index'))


import os
import uuid
import numpy as np
from flask import Blueprint, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from preprocessing import process_and_save
from PIL import Image
import tensorflow as tf
import pickle
import joblib

routes_blueprint = Blueprint('routes', __name__)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Models (32x32)
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "best_cnn.keras")
SVM_MODEL_PATH = os.path.join(MODEL_DIR, "svm_rbf.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")  # optional

# Load CNN
model = None
model_load_error = None
if os.path.exists(CNN_MODEL_PATH):
    try:
        model = tf.keras.models.load_model(CNN_MODEL_PATH)
        print("Loaded CNN model:", CNN_MODEL_PATH)
    except Exception as e:
        model = None
        model_load_error = f"Failed to load CNN model at {CNN_MODEL_PATH}: {e}"
else:
    model_load_error = f"CNN model not found at {CNN_MODEL_PATH}"

# Feature extractor
feature_extractor = None
if model:
    try:
        feature_extractor = tf.keras.Model(
            inputs=model.input, 
            outputs=model.get_layer("deep_feat").output
        )
        print("Feature extractor ready (deep_feat)")
    except Exception as e:
        print("Feature extractor error:", e)

# Load SVM
svm = None
svm_load_error = None
if os.path.exists(SVM_MODEL_PATH):
    try:
        with open(SVM_MODEL_PATH, "rb") as f:
            svm = pickle.load(f)
        print("Loaded SVM:", SVM_MODEL_PATH)
    except Exception as e:
        svm_load_error = f"Failed to load SVM: {e}"
else:
    svm_load_error = f"SVM file not found at {SVM_MODEL_PATH}"

# Optional scaler
scaler = None
if os.path.exists(SCALER_PATH):
    try:
        scaler = joblib.load(SCALER_PATH)
    except:
        scaler = None

# Routes
@routes_blueprint.route('/')
def index():
    return render_template('index.html')

@routes_blueprint.route('/architecture')
def architecture():
    return render_template('architecture.html')

@routes_blueprint.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('routes.index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('routes.index'))

    if file and allowed_file(file.filename):
        original_filename = secure_filename(file.filename)
        unique_prefix = uuid.uuid4().hex[:8]
        filename = f"{unique_prefix}_{original_filename}"
        upload_path = os.path.join(UPLOADS_DIR, filename)
        file.save(upload_path)

        # preprocessing
        input_arr, processed_path, did_process, crop_file_list = process_and_save(
            upload_path=upload_path,
            out_folder=UPLOADS_DIR,
            original_filename=filename
        )

        if input_arr is None:
            return render_template(
                'result.html',
                image_url=url_for('static', filename=f'uploads/{filename}'),
                processed_image_url="",
                result="Preprocessing failed.",
                uploaded_filename=filename,
                did_process=False,
                model_load_error=model_load_error,
                svm_load_error=svm_load_error,
                per_crop_probs=[]
            )

        # prediction logic ----------------------------------------
        result_text = "Prediction failed."
        per_crop_probs = []
        final_score = None

        try:
            if svm and feature_extractor:

                feats = feature_extractor.predict(input_arr, verbose=0)
                feats_2d = feats.reshape(feats.shape[0], -1)

                # per-crop probabilities
                probs = []
                for i in range(feats_2d.shape[0]):
                    try:
                        p = svm.predict_proba([feats_2d[i]])[0][1]
                    except:
                        # fallback using decision function
                        try:
                            s = svm.decision_function([feats_2d[i]])[0]
                            p = 1.0 / (1.0 + np.exp(-s))
                        except:
                            p = 0.5
                    probs.append(float(p))

                per_crop_probs = probs

                # -----------------------------
                # 🔥 USE ONLY TOP 35% CROPS
                # -----------------------------
                probs_sorted = sorted(probs, reverse=True)
                k = max(1, int(0.50 * len(probs_sorted)))
                top_probs = probs_sorted[:k]

                final_prob = float(np.mean(top_probs))
                final_score = final_prob

                if final_prob >= 0.5:
                    result_text = f"Microplastic detected ({final_prob*100:.2f}% confidence) [Top 35% | CNN+SVM]"
                else:
                    result_text = f"Non-Microplastic ({(1-final_prob)*100:.2f}% confidence) [Top 35% | CNN+SVM]"

            else:
                # fallback CNN only
                if model:
                    preds = model.predict(input_arr, verbose=0).reshape(-1)
                    per_crop_probs = [float(x) for x in preds]

                    preds_sorted = sorted(per_crop_probs, reverse=True)
                    k = max(1, int(0.50 * len(preds_sorted)))
                    top_preds = preds_sorted[:k]

                    p = float(np.mean(top_preds))
                    final_score = p

                    if p >= 0.5:
                        result_text = f"Microplastic detected ({p*100:.2f}% confidence) [Top 35% | CNN only]"
                    else:
                        result_text = f"Non-Microplastic ({(1-p)*100:.2f}% confidence) [Top 35% | CNN only]"
                else:
                    result_text = "No model available."

        except Exception as e:
            print("Prediction error:", e)
            result_text = "Prediction failed. See server logs."

        # build URLs
        image_url = url_for('static', filename=f'uploads/{filename}')
        processed_image_url = url_for('static', filename=f'uploads/{os.path.basename(processed_path)}') if processed_path else image_url

        return render_template(
            'result.html',
            image_url=image_url,
            processed_image_url=processed_image_url,
            result=result_text,
            uploaded_filename=filename,
            did_process=did_process,
            model_load_error=model_load_error,
            svm_load_error=svm_load_error,
            per_crop_probs=per_crop_probs,
            final_score=final_score
        )

    return redirect(url_for('routes.index'))
