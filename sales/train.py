from zipfile import ZipFile
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from common import dataset, finish, regression, positive

CATEGORIES = ["Gender", "Age", "Occupation", "City_Category",
              "Stay_In_Current_City_Years", "Marital_Status"]
PRODUCT = ["Product_Category_1", "Product_Category_2", "Product_Category_3"]


def features(rows, history):
    positive(rows, [PRODUCT[0]])
    categorical = rows[CATEGORIES].astype(str)
    result = pd.get_dummies(categorical, dtype=float)
    result[PRODUCT] = rows[PRODUCT].astype(float).fillna(-1)
    result["category_count"] = rows[PRODUCT].notna().sum(axis=1)
    for key in ["User_ID", "Product_ID"]:
        if rows[key].isna().any():
            raise ValueError(f"Missing {key}")
        result[key + "_mean"] = rows[key].map(history[key]["mean"]).fillna(history["mean"])
        result[key + "_count"] = rows[key].map(history[key]["size"]).fillna(0)
    return result


def predict(bundle, rows):
    model, history, columns = bundle
    return model.predict(features(rows, history).reindex(columns=columns, fill_value=0))


def train():
    with ZipFile(dataset("friday.zip")) as archive:
        rows = pd.read_csv(archive.open("train.csv")).dropna(subset=["Purchase"])
    pool, test = train_test_split(rows, test_size=0.2, random_state=42)
    # Disjoint reference rows keep each training row's purchase out of its features.
    reference, train_rows = train_test_split(pool, test_size=0.55, random_state=42)
    history = {"mean": reference.Purchase.mean()}
    for key in ["User_ID", "Product_ID"]:
        history[key] = reference.groupby(key).Purchase.agg(["mean", "size"])
    x = features(train_rows, history)
    model = XGBRegressor(n_estimators=180, learning_rate=.09, max_depth=7,
                         tree_method="hist", n_jobs=3, random_state=42)
    model.fit(x, train_rows.Purchase)
    bundle = model, history, x.columns
    pred = predict(bundle, test)
    finish("sales", bundle, reference_rows=len(reference), fit_rows=len(x),
           **regression(test.Purchase, pred, pool.Purchase.median()))


if __name__ == "__main__":
    train()
