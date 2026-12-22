from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
DATA_FILE = DATA_DIR / "experiments.json"
DATA_DIR.mkdir(exist_ok=True)

if not DATA_FILE.exists():
    DATA_FILE.write_text("[]", encoding="utf-8")


def load_experiments():
    contents = DATA_FILE.read_text(encoding="utf-8")
    return json.loads(contents) if contents.strip() else []


def save_experiments(experiments):
    temp = DATA_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(experiments, indent=2), encoding="utf-8")
    temp.replace(DATA_FILE)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/experiments", methods=["GET"])
def get_experiments():
    return jsonify(load_experiments())


@app.route("/api/experiments", methods=["POST"])
def create_experiment():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    description = str(data.get("description", "")).strip()

    if not name:
        return jsonify({"error": "Experiment name is required"}), 400

    experiment = {
        "id": uuid.uuid4().hex[:10],
        "name": name[:100],
        "description": description[:1000],
        "status": "created",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    experiments = load_experiments()
    experiments.insert(0, experiment)
    save_experiments(experiments)
    return jsonify(experiment), 201


@app.route("/api/experiments/<experiment_id>", methods=["DELETE"])
def delete_experiment(experiment_id):
    experiments = load_experiments()
    updated = [experiment for experiment in experiments if experiment["id"] != experiment_id]
    if len(updated) == len(experiments):
        return jsonify({"error": "Experiment not found"}), 404

    save_experiments(updated)
    return jsonify({"success": True})


@app.route("/api/health")
def health():
    return jsonify({"status": "online"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
