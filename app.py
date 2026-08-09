import os
import io
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image

from pipeline import run_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"))


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "请上传一张图片"}), 400
    file = request.files["image"]
    user_desc = request.form.get("desc", "")
    mode = request.form.get("mode", "fine")

    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    result = run_pipeline(img, user_desc, mode=mode)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
