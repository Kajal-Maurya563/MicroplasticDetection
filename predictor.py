import numpy as np
from tensorflow.keras.models import load_model
import joblib

CNN_MODEL = "best_cnn.keras"
SVM_MODEL = "svm_model.pkl"

cnn = load_model(CNN_MODEL)
svm = joblib.load(SVM_MODEL)


def predict_from_processed(processed):
    x = np.expand_dims(processed, axis=0)
    cnn_prob = cnn.predict(x, verbose=0)[0]

    svm_input = cnn_prob.reshape(1, -1)
    svm_pred = svm.predict(svm_input)[0]

    return svm_pred, float(max(cnn_prob))


# ---------------------------------------------------
# If multi-crop → compute best tile using CNN score
# ---------------------------------------------------
def evaluate_crops(crops):
    best_score = -1
    best_item = None

    for item in crops:
        pred, score = predict_from_processed(item["processed"])
        item["svm_pred"] = pred
        item["cnn_score"] = score

        if score > best_score:
            best_score = score
            best_item = item

    return best_item
