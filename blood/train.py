from zipfile import ZipFile
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from common import dataset, finish, positive

FIELDS = ["recency", "frequency", "months"]


def features(rows):
    positive(rows, ["recency", "months"], allow_zero=True)
    positive(rows, ["frequency"])
    x = rows[FIELDS].astype(float).copy()
    if (x.recency > x.months).any() or (x % 1 != 0).any().any():
        raise ValueError("Use whole counts and recency no greater than months.")
    x["rate"] = x.frequency / (1 + x.months)
    return x


def predict(model, rows):
    return model.predict_proba(features(rows))[:, 1]


def train():
    with ZipFile(dataset("blood.zip")) as archive:
        rows = pd.read_csv(archive.open("transfusion.data"))
    rows.columns = ["recency", "frequency", "volume", "months", "returned"]
    train_rows, test = train_test_split(rows, stratify=rows.returned,
                                       random_state=42, test_size=.25)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                   random_state=42, n_jobs=2)
    model.fit(features(train_rows), train_rows.returned)
    scores = predict(model, test)
    y = test.returned
    finish("blood", model, test_rows=len(y), roc_auc=roc_auc_score(y, scores),
           average_precision=average_precision_score(y, scores),
           positive_rate=y.mean(), brier=brier_score_loss(y, scores),
           estimated_returns=scores.sum(), observed_returns=int(y.sum()))


if __name__ == "__main__":
    train()
