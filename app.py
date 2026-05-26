from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os
import json

from blockchain import Blockchain
from datetime import datetime

# ---------------- APP SETUP ----------------

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

# ---------------- LOAD MODEL ----------------

model = tf.keras.models.load_model("currency_cnn.h5")

# ---------------- BLOCKCHAIN ----------------

blockchain = Blockchain()

# ---------------- CURRENCY RECORD TRACKER ----------------

def update_currency_record(serial_number, result):

    if not os.path.exists("currency_records.json"):

        with open("currency_records.json", "w") as file:

            json.dump({}, file)

    with open("currency_records.json", "r") as file:

        records = json.load(file)

    if serial_number not in records:

        records[serial_number] = {

            "times_verified": 1,

            "last_result": result,

            "last_verified": str(datetime.now())
        }

    else:

        records[serial_number]["times_verified"] += 1

        records[serial_number]["last_result"] = result

        records[serial_number]["last_verified"] = str(datetime.now())

    with open("currency_records.json", "w") as file:

        json.dump(records, file, indent=4)

    return records[serial_number]

# ---------------- CNN PREDICTION ----------------

def predict_currency(path):

    img = cv2.imread(path)

    img = cv2.resize(img, (224,224))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    confidence = prediction * 100

    if prediction >= 0.5:

        return "REAL NOTE ✅", round(confidence,2)

    else:

        return "FAKE NOTE ❌", round(100-confidence,2)

# ---------------- HOME ROUTE ----------------

@app.route("/", methods=["GET", "POST"])

def home():

    result = None
    confidence = None
    filename = None
    times_verified = None
    last_verified = None
    serial_number = None

    if request.method == "POST":

        file = request.files["image"]

        filepath = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        file.save(filepath)

        # ---------------- PREDICTION ----------------

        result, confidence = predict_currency(filepath)

        filename = file.filename

        # ---------------- SERIAL NUMBER ----------------

        serial_number = file.filename

        # ---------------- UPDATE RECORD ----------------

        record = update_currency_record(

            serial_number,
            result
        )

        times_verified = record["times_verified"]

        last_verified = record["last_verified"]

        # ---------------- BLOCKCHAIN ----------------

        previous_block = blockchain.get_previous_block()

        previous_proof = previous_block['proof']

        proof = blockchain.proof_of_work(previous_proof)

        previous_hash = blockchain.hash(previous_block)

        data = {

            "serial_number": serial_number,

            "filename": file.filename,

            "result": result,

            "confidence": str(confidence),

            "times_verified": times_verified,

            "timestamp": str(datetime.now())
        }

        blockchain.create_block(

            proof,
            previous_hash,
            data
        )

        # ---------------- SAVE BLOCKCHAIN ----------------

        with open("blockchain_log.json", "w") as file:

            json.dump(

                blockchain.chain,
                file,
                indent=4
            )

    return render_template(

        "index.html",

        result=result,

        confidence=confidence,

        filename=filename,

        times_verified=times_verified,

        last_verified=last_verified,

        serial_number=serial_number
    )

# ---------------- RUN APP ----------------

if __name__ == "__main__":

    app.run(debug=True)