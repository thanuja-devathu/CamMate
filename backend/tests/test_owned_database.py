import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.owned_database import DatabaseIdentity, OwnedDatabaseError, _database_url, _read_identity, _verify, provision, remove


class OwnedDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.record = Path(self.folder.name) / "database.json"
        self.name = "cammate_" + "a" * 32
        self.token = "b" * 64

    def write_record(self, **overrides):
        values = {"name": self.name, "token": self.token, "oid": 123}
        values.update(overrides)
        self.record.write_text(json.dumps(values))

    def test_refuses_unrecognized_database_names_and_invalid_records(self):
        for values in ({"name": "postgres"}, {"name": "cammate_shared"}, {"oid": None}, {"token": "short"}):
            with self.subTest(values=values):
                self.write_record(**values)
                with patch("core.owned_database.psycopg.connect") as connect:
                    with self.assertRaises(OwnedDatabaseError):
                        remove("unused", self.record)
                    connect.assert_not_called()

    def test_refuses_changed_database_identity_or_owner(self):
        identity = DatabaseIdentity(self.name, self.token, 123)
        for row in (None, (123, False, "cammate-installation:" + self.token),
                    (123, True, "other"), (124, True, "cammate-installation:" + self.token)):
            with self.subTest(row=row), self.assertRaises(OwnedDatabaseError):
                _verify(identity, row)
        self.assertEqual(_verify(identity, (123, True, "cammate-installation:" + self.token)), 123)

    def test_refuses_symlinked_ownership_record(self):
        other = self.record.with_name("other.json")
        other.write_text(json.dumps({"name": self.name, "token": self.token, "oid": 123}))
        self.record.symlink_to(other)
        with patch("core.owned_database.psycopg.connect") as connect:
            with self.assertRaises(OwnedDatabaseError):
                remove("unused", self.record)
            connect.assert_not_called()

    def test_malformed_record_is_reported_without_connecting(self):
        self.record.write_text("{")
        with self.assertRaises(OwnedDatabaseError):
            _read_identity(self.record)

    def test_missing_previously_created_database_is_not_recreated(self):
        self.write_record()
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = ("postgres",)
        with patch("core.owned_database.psycopg.connect") as connect, \
                patch("core.owned_database._lookup", return_value=None):
            connect.return_value.__enter__.return_value = connection
            with self.assertRaisesRegex(OwnedDatabaseError, "no longer exists"):
                provision("postgresql://localhost/postgres", self.record)
        connection.execute.assert_called_once_with("SELECT current_database()")

    def test_database_url_preserves_options_and_rejects_database_override(self):
        self.assertEqual(_database_url("postgresql://localhost/postgres?sslmode=require", self.name),
                         f"postgresql://localhost/{self.name}?sslmode=require")
        for value in ("postgresql://localhost/postgres?dbname=other", "host=localhost dbname=postgres"):
            with self.subTest(value=value), self.assertRaises(OwnedDatabaseError):
                _database_url(value, self.name)
