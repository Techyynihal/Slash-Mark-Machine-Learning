import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import tasks


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.db = tasks.connect(":memory:")
        self.addCleanup(self.db.close)

    def test_persistence(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.db"
            db = tasks.connect(path)
            tasks.add(db, "  Read    notes ")
            db.close()
            db = tasks.connect(path)
            self.assertEqual(tasks.listing(db)[0]["description"], "Read notes")
            db.close()

    def test_priority(self):
        first = tasks.add(self.db, "A", "low")
        second = tasks.add(self.db, "B")
        self.assertEqual(tasks.listing(self.db)[0]["id"], second)
        tasks.change(self.db, "priority", first, "high")
        self.assertEqual(tasks.listing(self.db)[0]["id"], first)

    def test_remove(self):
        key = tasks.add(self.db, "A")
        tasks.change(self.db, "remove", key)
        self.assertFalse(tasks.listing(self.db, True))
        self.assertGreater(tasks.add(self.db, "B"), key)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            tasks.add(self.db, "   ")
        with self.assertRaises(ValueError):
            tasks.change(self.db, "remove", 42)
        with self.assertRaises(ValueError):
            tasks.add(self.db, "A", "invalid")

    def test_completion(self):
        key = tasks.add(self.db, "Read")
        tasks.change(self.db, "done", key)
        self.assertFalse(tasks.recommend(self.db, "Read"))
        tasks.change(self.db, "reopen", key)
        self.assertTrue(tasks.recommend(self.db, "Read"))

    def test_relevance(self):
        tasks.add(self.db, "Python tutorial", "high")
        key = tasks.add(self.db, "Python test", "low")
        tasks.add(self.db, "Buy milk")
        matches = tasks.recommend(self.db, "PYTHON test")
        self.assertEqual(len(matches), 2)
        self.assertEqual(matches[0][1]["id"], key)
        self.assertFalse(tasks.recommend(self.db, "swimming"))

    def test_limit_and_ties(self):
        for _ in range(4):
            tasks.add(self.db, "Read notes")
        key = tasks.add(self.db, "Read notes", "high")
        matches = tasks.recommend(self.db, "notes")
        self.assertEqual(len(matches), 3)
        self.assertEqual(matches[0][1]["id"], key)
