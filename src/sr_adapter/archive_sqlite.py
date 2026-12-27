"""Common transaction boundaries for local, immutable SR projections."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3


def create(path, tables, rows, indexes=()):
    """Write one new file. All DDL and identifiers must come from local constants."""
    path = Path(path).absolute()
    with path.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            for name, schema in tables.items():
                db.execute(f"CREATE TABLE {name}({schema}) WITHOUT ROWID")
                if rows[name]:
                    params = ",".join("?" for _ in rows[name][0])
                    db.executemany(f"INSERT INTO {name} VALUES ({params})", rows[name])
            for sql in indexes:
                db.execute(sql)
            db.commit()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@contextmanager
def snapshot(path, label):
    with closing(sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if (db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError(f"Invalid {label} archive structure")
        yield db


def check_rows(db, rows, label):
    for name, expected in rows.items():
        if sorted(db.execute(f"SELECT * FROM {name}")) != expected:
            raise ValueError(f"{label} projection mismatch in {name}")
