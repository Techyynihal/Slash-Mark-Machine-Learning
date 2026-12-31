"""Shared local cache, model persistence and scoring."""
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
import json
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "house.zip": "https://lms.slashmark.in/d/Source-code/ml/house-price-prediction-master.zip",
    "blood.zip": "https://archive.ics.uci.edu/static/public/176/blood+transfusion+service+center.zip",
    "friday.zip": "https://www.kaggle.com/api/v1/datasets/download/sdolezel/black-friday",
}
CHECKSUMS = {'friday.zip': 'bd01edd2a4bb51e51576ca0b56062cbe298b9f63c0290eb617fcb00d32e56dd1', 'mnist.npz': '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1', 'blood.zip': '95c39e2e05972bdc8a9c6fe521184cc8284578885d5b3e0c553d3f7dd9543221', 'house.zip': 'f18be5dca5d0aefe1ee31c55aad6225626ce902c14e21d9bcd23a23a3e92b41d'}


def dataset(name):
    path = ROOT / "data" / name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(SOURCES[name], timeout=90) as response:
            content = response.read()
    if sha256(content).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Unexpected data for {name}. Check the source and file in data/.")
    if not path.exists():
        path.write_bytes(content)
    return path


def finish(name, model, **metrics):
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    joblib.dump(model, folder / (name + ".joblib"), compress=2)
    output = json.dumps(metrics, indent=2, default=float)
    (folder / (name + ".json")).write_text(output, encoding="utf8")
    print(output)


def regression(y, pred, baseline):
    return dict(test_rows=len(y), mae=mean_absolute_error(y, pred),
                rmse=root_mean_squared_error(y, pred), r2=r2_score(y, pred),
                baseline_mae=mean_absolute_error(y, np.full(len(y), baseline)))


def positive(frame, columns, allow_zero=False):
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0 if allow_zero else values <= 0).any():
        raise ValueError(f"Check numeric ranges for {columns}")
