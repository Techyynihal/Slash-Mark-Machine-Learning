"""Score a CSV or a single handwritten digit image with a locally trained model."""
import argparse
import joblib
import pandas as pd
from common import ROOT
from blood import train as blood
from housing import train as housing
from digits import train as digits
from sales import train as sales

PROJECTS = {"digits": digits, "housing": housing, "blood": blood, "sales": sales}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=PROJECTS)
    parser.add_argument("input")
    args = parser.parse_args()
    path = ROOT / "models" / (args.project + ".joblib")
    if not path.exists():
        parser.error(f"Run python -m {args.project}.train first")
    try:
        model = joblib.load(path)
        if args.project == "digits":
            digits.predict(model, args.input)
            return
        rows = pd.read_csv(args.input)
        if rows.empty:
            raise ValueError("CSV has no rows")
        values = PROJECTS[args.project].predict(model, rows)
        rows["prediction"] = values
        print(rows.to_csv(index=False, float_format="%.4f"), end="")
        if args.project == "blood":
            print(f"Expected donor returns across these rows: {values.sum():.2f}")
    except (KeyError, ValueError, TypeError, OSError, EOFError) as error:
        parser.error(f"Check input file and columns: {error}")


if __name__ == "__main__":
    main()
