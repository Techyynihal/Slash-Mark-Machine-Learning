"""Command line interface for Simple Task List."""
import argparse
import sqlite3
from contextlib import closing

import tasks


def show(row):
    mark = "x" if row["done"] else " "
    level = tasks.LEVELS[row["priority"]]
    print(f"[{mark}] #{row['id']} {level:6}  {row['description']}")


def main():
    parser = argparse.ArgumentParser(description="Simple Task List")
    commands = parser.add_subparsers(dest="action", required=True)
    add = commands.add_parser("add", help="Save a new task")
    add.add_argument("description")
    add.add_argument("-p", "--priority", choices=tasks.LEVELS, default="medium")
    commands.add_parser("list", help="List open tasks").add_argument(
        "--all", action="store_true", help="Include completed tasks")
    for name in ("remove", "done", "reopen", "priority"):
        command = commands.add_parser(name)
        command.add_argument("id", type=int)
        if name == "priority":
            command.add_argument("priority", choices=tasks.LEVELS)
    commands.add_parser("recommend", help="Find related open tasks").add_argument("query")
    args = parser.parse_args()
    try:
        with closing(tasks.connect()) as db:
            if args.action == "add":
                print(f"Added #{tasks.add(db, args.description, args.priority)}")
            elif args.action == "list":
                rows = tasks.listing(db, args.all)
                if not rows:
                    print("No tasks to show.")
                for row in rows:
                    show(row)
            elif args.action == "recommend":
                matches = tasks.recommend(db, args.query)
                if not matches:
                    print("No matching open tasks. Try another keyword.")
                for score, row in matches:
                    print(f"Similarity {score:.2f}", end="  ")
                    show(row)
            else:
                tasks.change(db, args.action, args.id, getattr(args, "priority", None))
                verb = "Removed" if args.action == "remove" else "Updated"
                print(f"{verb} #{args.id}")
    except (ValueError, OverflowError, sqlite3.Error, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
