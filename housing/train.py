from zipfile import ZipFile
import pandas as pd
from xgboost import XGBRegressor
from common import dataset, finish, positive, regression

BASE = ["bedrooms", "bathrooms", "sqft_living", "grade", "lat", "long", "yr_built"]
AREA = ["income", "schools", "hospitals", "crime_rate"]


def features(rows, area=False):
    fields = BASE + (AREA if area else [])
    positive(rows, ["sqft_living", "grade", "yr_built"])
    positive(rows, ["bedrooms", "bathrooms"] + (AREA if area else []), True)
    x = rows[fields].astype(float).copy()
    if not (x.lat.abs().le(90) & x.long.abs().le(180)).all():
        raise ValueError("Invalid coordinates")
    x["area_per_bedroom"] = x.sqft_living / x.bedrooms.clip(lower=1)
    return x


def predict(bundle, rows):
    model, area = bundle
    return model.predict(features(rows, area))


def train(neighborhoods=None):
    with ZipFile(dataset("house.zip")) as archive:
        rows = pd.read_csv(archive.open("house-price-prediction-master/kc_house_data.csv"))
    rows = rows.dropna(subset=BASE + ["date", "price"]).sort_values("date")
    area = neighborhoods is not None
    if area:
        local = pd.read_csv(neighborhoods)
        rows = rows.merge(local[["zipcode"] + AREA], how="left", on="zipcode",
                          validate="many_to_one")
    x = features(rows, area)
    cutoff = rows.date.iloc[int(.8 * len(rows))]
    test = rows.date >= cutoff
    fit = ~test & ~rows.id.isin(rows.loc[test, "id"])
    model = XGBRegressor(n_estimators=240, learning_rate=.07, max_depth=6,
                         n_jobs=2, random_state=42)
    model.fit(x.loc[fit], rows.price[fit])
    finish("housing", (model, area), neighborhood_features=area, fit_rows=int(fit.sum()),
           **regression(rows.price[test], model.predict(x.loc[test]), rows.price[fit].median()))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--neighborhoods", help="One row per ZIP code")
    train(parser.parse_args().neighborhoods)
