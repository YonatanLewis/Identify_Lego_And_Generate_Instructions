from __future__ import annotations
from pathlib import Path
import os
import webbrowser
import random

from flask import Flask, render_template, request, send_file, abort, url_for
from PIL import Image

from webapp.predict import PartPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_CANDIDATES = [
    PROJECT_ROOT / "data" / "images",
    PROJECT_ROOT / "data" / "legoPartsDataset",
]

UPLOAD_DIR = PROJECT_ROOT / "webapp" / "_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
predictor = PartPredictor(PROJECT_ROOT)#create the predictor

REF_CACHE: dict[str, Path] = {}#cache for the reference images


def _safe_filename(name: str) -> str: #security
    keep = "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " "))
    return keep.strip().replace(" ", "_") or "upload.jpg"


def _find_reference_image_for_part(part_num: str) -> Path | None:
    part_num = str(part_num)

    if part_num in REF_CACHE and REF_CACHE[part_num].exists():
        return REF_CACHE[part_num]

    exts = (".jpg", ".jpeg", ".png", ".webp")
    #search for the reference image in the dataset
    for root in DATASET_CANDIDATES: #search for the reference image in the dataset  
        base = root / part_num #get the path to the reference image
        if not base.exists():
            continue

        candidates = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        if candidates:
            chosen = random.choice(candidates)
            REF_CACHE[part_num] = chosen #cache the reference image
            return chosen

    return None


@app.route("/ref/<part_num>") 
def ref_image(part_num: str):
    ref = _find_reference_image_for_part(part_num)
    if ref is None:
        abort(404)
    return send_file(ref)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template(
            "index.html",
            prediction=None,
            topk=None,
            error=None,
            upload_url=None,
        )

    if "image" not in request.files:
        return render_template(
            "index.html",
            prediction=None,
            topk=None,
            error="No file uploaded.",
            upload_url=None,
        )

    f = request.files["image"]
    if not f or f.filename == "":
        return render_template(
            "index.html",
            prediction=None,
            topk=None,
            error="No file selected.",
            upload_url=None,
        )

    filename = _safe_filename(f.filename)
    saved_path = UPLOAD_DIR / filename
    f.save(saved_path)

    try:
        img = Image.open(saved_path)

        topk_list = predictor.predict_topk(img, k=5)
        best_part, best_prob = topk_list[0]
        prediction = {"part": best_part, "prob": best_prob}

        topk = []
        for part, prob in topk_list:
            topk.append({
                "part": part,
                "prob": prob,
                "ref_url": url_for("ref_image", part_num=part),
            })

        upload_url = url_for("uploaded_file", filename=filename)

        return render_template(
            "index.html",
            prediction=prediction,
            topk=topk,
            error=None,
            upload_url=upload_url,
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=None,
            topk=None,
            error=str(e),
            upload_url=None,
        )


@app.route("/upload/<filename>")
def uploaded_file(filename: str):
    p = UPLOAD_DIR / filename
    if not p.exists():
        abort(404)
    return send_file(p)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    url = f"http://127.0.0.1:{port}/"
    try:
        webbrowser.open(url)
    except:
        pass
    app.run(host="127.0.0.1", port=port, debug=True)
