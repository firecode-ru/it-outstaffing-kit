"""Два запроса на один заказ. Учебная модель Firecode, Python 3.10+."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from sqlite3 import connect
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest


def setup(path: Path, safe: bool):
    with closing(connect(path)) as db:
        db.executescript("""
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer TEXT NOT NULL,
                operation TEXT NOT NULL,
                cart TEXT NOT NULL
            );
            CREATE TABLE outbox (
                order_id INTEGER PRIMARY KEY REFERENCES orders(id)
            );
        """)
        if safe:
            db.execute("CREATE UNIQUE INDEX one_attempt ON orders(customer, operation)")


def checkout(path, operation="A", cart="book", customer="alice", *, gate=None,
             broken=False, fail_after_insert=False):
    """Входные данные условны. cart обозначает уже нормализованное содержимое."""
    key = (customer, operation)
    query = "SELECT id, cart FROM orders WHERE customer=? AND operation=?"
    with closing(connect(path, timeout=10, isolation_level=None)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        if broken:
            # Два независимых чтения могут оба вернуть пустой результат.
            previous = db.execute(query, key).fetchone()
            if previous:
                return previous[0]
        if gate:
            gate.wait(timeout=10)
        # В SQLite явная транзакция объединяет заказ и запись на отправку.
        with db:
            db.execute("BEGIN")
            sql = "INSERT INTO orders(customer,operation,cart) VALUES(?,?,?)"
            if not broken:
                sql += " ON CONFLICT(customer,operation) DO NOTHING"
            inserted = db.execute(sql, (*key, cart))
            if inserted.rowcount == 0:
                order_id, original = db.execute(query, key).fetchone()
                if original != cart:
                    raise ValueError("Ключ уже использован для другой корзины")
                return order_id
            if fail_after_insert:
                raise RuntimeError("Учебный сбой до записи в outbox")
            db.execute("INSERT INTO outbox(order_id) VALUES(?)", (inserted.lastrowid,))
            return inserted.lastrowid


def counts(path):
    with closing(connect(path)) as db:
        return db.execute(
            "SELECT (SELECT count(*) FROM orders), (SELECT count(*) FROM outbox)"
        ).fetchone()


def race(path, broken):
    gate = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(checkout, path, gate=gate, broken=broken) for _ in range(2)]
        return sorted(task.result() for task in tasks)


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "orders.db"
        setup(self.path, safe=True)

    def test_control_reproduces_duplicate(self):
        control = self.path.with_name("control.db")
        setup(control, safe=False)
        self.assertEqual(race(control, broken=True), [1, 2])
        self.assertEqual(counts(control), (2, 2))

    def test_parallel_retries(self):
        self.assertEqual(race(self.path, broken=False), [1, 1])
        self.assertEqual(counts(self.path), (1, 1))

    def test_response_lost_after_commit(self):
        checkout(self.path)  # Ответ потерян после фиксации заказа.
        self.assertEqual(checkout(self.path), 1)
        self.assertEqual(counts(self.path), (1, 1))

    def test_new_intent_same_cart(self):
        checkout(self.path)
        self.assertEqual(checkout(self.path, operation="B"), 2)
        self.assertEqual(counts(self.path), (2, 2))

    def test_changed_cart_same_operation(self):
        checkout(self.path)
        with self.assertRaises(ValueError):
            checkout(self.path, cart="pen")
        self.assertEqual(checkout(self.path, cart="book"), 1)
        self.assertEqual(counts(self.path), (1, 1))

    def test_separate_customers(self):
        checkout(self.path)
        self.assertEqual(checkout(self.path, customer="bob"), 2)
        self.assertEqual(counts(self.path), (2, 2))

    def test_rollback_then_retry(self):
        with self.assertRaises(RuntimeError):
            checkout(self.path, fail_after_insert=True)
        self.assertEqual(counts(self.path), (0, 0))
        self.assertEqual(checkout(self.path), 1)
        self.assertEqual(counts(self.path), (1, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
