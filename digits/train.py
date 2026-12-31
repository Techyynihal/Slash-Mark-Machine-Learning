import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from common import dataset, finish


def pixels(images):
    values = np.asarray(images, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (28, 28):
        raise ValueError("Expected a batch of 28 by 28 images")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 255:
        raise ValueError("Pixels must be in [0, 255]")
    return values.reshape(len(values), 784) / 255


def predict(model, filename):
    with Image.open(filename) as image:
        gray = image.convert("L")
        if np.asarray(gray).mean() > 127:
            gray = ImageOps.invert(gray)
        box = gray.point(lambda v: 255 if v > 50 else 0).getbbox()
        if not box or gray.getextrema()[0] == gray.getextrema()[1]:
            raise ValueError("Blank digit image")
        crop = gray.crop(box)
        scale = 20 / max(crop.size)
        crop = crop.resize(tuple(max(1, round(d * scale)) for d in crop.size))
        canvas = Image.new("L", (28, 28))
        y, x = np.indices((crop.height, crop.width))
        weights = np.asarray(crop)
        dx = round(13.5 - np.average(x, weights=weights))
        dy = round(13.5 - np.average(y, weights=weights))
        canvas.paste(crop, (dx, dy))
    scores = model.predict_proba(pixels([canvas]))[0]
    print(f"Digit {scores.argmax()} | model score {scores.max():.3f}")


def train():
    with np.load(dataset("mnist.npz")) as data, threadpool_limits(limits=2):
        model = MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=256,
                              random_state=42, max_iter=35, early_stopping=True,
                              n_iter_no_change=4, tol=0.001)
        model.fit(pixels(data["x_train"]), data["y_train"])
        y = data["y_test"]
        pred = model.predict(pixels(data["x_test"]))
        matrix = confusion_matrix(y, pred)
        np.fill_diagonal(matrix, 0)
        a, b = np.unravel_index(matrix.argmax(), matrix.shape)
        finish("digits", model, test_rows=len(y), accuracy=accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro"), epochs=model.n_iter_,
               most_frequent_error=f"{a} read as {b} ({matrix[a,b]} cases)")


if __name__ == "__main__":
    train()
