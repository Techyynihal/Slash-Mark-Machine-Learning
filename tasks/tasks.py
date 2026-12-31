"""Local task storage with stable IDs."""
import sqlite3
from pathlib import Path

LEVELS = ("low", "medium", "high")


def connect(path=Path(__file__).with_name("tasks.db")):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        description TEXT NOT NULL,
        priority INTEGER NOT NULL CHECK(priority BETWEEN 0 AND 2),
        done INTEGER DEFAULT 0
    )""")
    return db


def clean(text):
    text = " ".join(text.split())
    if not text or not text.isprintable():
        raise ValueError("Enter a description with visible text.")
    return text


def add(db, description, priority="medium"):
    with db:
        return db.execute("INSERT INTO tasks(description, priority) VALUES (?, ?)",
                          (clean(description), LEVELS.index(priority))).lastrowid


def change(db, action, task_id, priority=None):
    with db:
        if action == "priority":
            result = db.execute("UPDATE tasks SET priority=? WHERE id=?",
                                (LEVELS.index(priority), task_id))
        elif action == "remove":
            result = db.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        elif action in ("done", "reopen"):
            result = db.execute("UPDATE tasks SET done=? WHERE id=?",
                                (action == "done", task_id))
        else:
            raise ValueError("Unknown action.")
        if not result.rowcount:
            raise ValueError(f"No task with ID {task_id}.")


def listing(db, include_done=False):
    return db.execute("""SELECT * FROM tasks WHERE done=0 OR ?
                         ORDER BY done, priority DESC, id""", (include_done,)).fetchall()


def recommend(db, query):
    """Rank open tasks by text overlap, keeping priority order for ties."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    query = clean(query)
    rows = listing(db)
    if not rows:
        return []
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\w+", sublinear_tf=True)
    if not vectorizer.build_analyzer()(query):
        raise ValueError("Include a word in your search.")
    texts = [row["description"] for row in rows]
    if not any(vectorizer.build_analyzer()(text) for text in texts):
        return []
    matrix = vectorizer.fit_transform(texts)
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    ranked = sorted(zip(scores, rows), key=lambda pair: -pair[0])
    return [(score, row) for score, row in ranked if score > 0][:3]
