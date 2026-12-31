# Slash Mark Machine Learning

Six Python projects by Nihal Feroj Tamboli. Each project has a command-line entry point. The four supervised models train locally and save their fitted models and evaluation metrics in `models/`.

| Project | Evaluation | Output |
|---|---|---|
| [Simple Task List](tasks/) | 7 tests passed | [Example search](docs/tasks.png) |
| [XGBoost Home Price Prediction](housing/) | R² 0.838 on 4,331 later sales | [Results](docs/housing.png) |
| [MNIST Digit Classification](digits/) | 97.70% accuracy on 10,000 images | [Results](docs/digits.png) |
| [Blood Donation Forecast](blood/) | ROC AUC 0.760 on 187 held-out donors | [Results](docs/blood.png) |
| [Black Friday Sales Prediction](sales/) | R² 0.746 on 110,014 purchases | [Results](docs/sales.png) |
| [Music Recommendation System](music/) | Hit@3 of 32/40 on simulated histories | [Results](docs/music.png) |

## Setup

Use Python 3.12 and run commands from the cloned repository root.

```sh
git clone https://github.com/Techyynihal/Slash-Mark-Machine-Learning.git
cd Slash-Mark-Machine-Learning
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r requirements.txt
```

The first training run needs internet access. [common.py](common.py) downloads each dataset, checks its SHA-256 digest and caches it under `data/`. If a download is blocked, use the dataset links below to place the same archive there with its indicated filename. Only load model files you trained yourself. Training again overwrites that project's local model. Results may vary slightly across library versions.

## 1. Simple Task List

```sh
python tasks/main.py add "Review Python notes" -p high
python tasks/main.py add "Practice Python interview questions" -p low
python tasks/main.py list
python tasks/main.py recommend "Python interview"
```

SQLite keeps tasks between sessions. The recommender ranks open tasks by TF-IDF cosine similarity, with priority breaking ties. See [task commands](tasks/README.md) for priority, completion, reopening and removal. Run the commands there from inside the tasks folder.

## 2. XGBoost Home Price Prediction

```sh
python -m housing.train
python predict.py housing housing/example.csv
```

The [Slash Mark starter](https://lms.slashmark.in/d/Source-code/ml/house-price-prediction-master.zip) (`house.zip`) contains King County sales. The model combines location, grade, construction year, living area, bedrooms, bathrooms and area per bedroom. The final roughly 20% of sales by date form the test set. Earlier sales of those properties are excluded from training. Mean absolute error was $80,961 versus $224,767 for a constant training-median prediction. This historical exercise is specific to this region and period.

**Neighborhood data:** The starter omits income, school and hospital counts, and crime rates. The reported score uses only available features. To include all four, supply a CSV with one row per ZIP code, covering every ZIP in the dataset. Use measurements available before the sales. The following row illustrates the schema only.

```csv
zipcode,income,schools,hospitals,crime_rate
98178,70000,3,2,0.8
```

Run `python -m housing.train --neighborhoods neighborhoods.csv`. For inference append the four numeric factors to the columns of [example.csv](housing/example.csv) using the same income and crime-rate units as training.

## 3. MNIST Digit Classification

```sh
python -m digits.train
python predict.py digits digits/seven.png
```

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) (`mnist.npz`) provides 60,000 training and 10,000 test images. A neural network with 128 and 64 hidden units trains on normalized pixels with early stopping. Macro F1 was 0.977. The most common error was predicting 3 for a 5 (16 times). For your own PNG or JPEG, use one clearly separated digit on a plain background. The predictor adjusts polarity, scales the ink and centers it by mass.

![MNIST test metrics and prediction](docs/digits.png)

## 4. Blood Donation Forecast

```sh
python -m blood.train
python predict.py blood blood/example.csv
```

The [UCI Blood Transfusion Service Center dataset](https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center) (`blood.zip`) records whether donors returned in March 2007. Enter months since last donation, donation count and months since first donation. A random forest uses these values plus donation frequency per elapsed month. Volume duplicates information in frequency and is omitted.

On a stratified 25% holdout, probabilities summed to 49 expected returns versus 44 observed. Average precision was 0.544 at a positive rate of 0.235. This evaluates historical donor behavior for one month. Use it for learning only.

## 5. Black Friday Sales Prediction

```sh
python -m sales.train
python predict.py sales sales/example.csv
```

The [Black Friday archive](https://www.kaggle.com/datasets/sdolezel/black-friday) (`friday.zip`) supplies labeled purchase amounts. This is a per-transaction estimate. There are no dates for a time-series backtest.

After reserving 20% for testing, 198,024 reference transactions provide historical mean purchases and counts by customer and product. An independent 242,030 rows train XGBoost using these aggregates, encoded demographics and product categories. Unknown IDs receive the reference mean and zero count. Missing optional categories use -1. Mean absolute error fell from 3,902 for a median baseline to 1,858 purchase units.

## 6. Music Recommendation System

```sh
python -m music.recommend u1 --evaluate
python -m music.recommend new --genre folk
```

The included fictional catalog and simulated listening histories let you try the system offline. It blends similar listeners' log play counts (50%), genre preference (40%) and popularity (10%). Heard tracks are excluded. Albums and playlists are ranked by the average score of their unseen tracks. New listeners can specify a genre or start with popular tracks.

Use `--catalog` and `--history` to supply CSVs matching [catalog.csv](music/catalog.csv) and [history.csv](music/history.csv). Use unique track names and one positive play count per user-track pair. Evaluation hides one random track per listener. The demo hit rate measures performance on the synthetic example only.

## Tests

```sh
python -m unittest discover -s tasks -v
python -m unittest -v
```

All 17 checks passed locally after training. The digit integration test skips until a digit model exists. Tests cover persistence, task ranking, invalid inputs, unseen customers, neighborhood features, image scaling, cold starts and exclusion of previously played tracks.
