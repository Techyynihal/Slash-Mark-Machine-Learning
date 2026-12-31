# Simple Task List

Manage a personal to-do list from the terminal. Tasks stay in a local SQLite
file beside the script. Git ignores the database so your list stays private.

## Quick start

Use Python 3.10 or newer. From the project directory, run the following
commands in a terminal. On Windows you can substitute `py` for `python`.

```sh
python -m pip install -r requirements.txt
python main.py add "Review Python notes" -p high
python main.py add "Buy groceries"
python main.py add "Practice Python interview questions" -p low
python main.py list
python main.py recommend "Python interview"
```

Use the IDs printed by the app. On a fresh database, the first task is #1.

```sh
python main.py priority 3 high
python main.py done 1
python main.py list --all
python main.py reopen 1
python main.py remove 2
```

Priority defaults to medium. The list shows high priority first and older
tasks first within each level. Completed tasks stay hidden unless you use
`--all`. Removing a task permanently deletes it. Use `done` to keep a record.

## Recommendations

The example query ranks “Practice Python interview questions” first because
both search terms appear in its description. “Buy groceries” has no overlap
and is omitted.

The app fits a scikit-learn TF-IDF vectorizer on open descriptions and
compares each normalized vector with the query using cosine similarity.
It returns up to three positive matches. Priority breaks ties, then creation
order. Scores measure word overlap. Synonyms without shared words will
be missed. All processing runs locally.

## Tests

Run `python -m unittest -v`. The tests use isolated databases and cover
persistence, ordering, deletion, validation, completion, and recommendation ranking.
