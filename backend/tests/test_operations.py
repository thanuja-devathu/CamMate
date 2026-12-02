import io
import logging
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import ConfigError, Settings, get_settings
from app.logging_setup import LOG_FILE_NAME, setup_logging


class ConfigErrorTests(unittest.TestCase):
    def test_authentication_accepts_current_and_legacy_environment_names(self):
        for prefix in ("CAMMATE_", "V2_"):
            with self.subTest(prefix=prefix), patch.dict("os.environ", {
                f"{prefix}AUTH_ENABLED": "true",
                f"{prefix}JWT_SECRET": "test-only-signing-key-with-at-least-32-bytes",
                f"{prefix}JWT_ISSUER": "test-issuer",
                f"{prefix}JWT_AUDIENCE": "test-audience",
            }, clear=True):
                settings = Settings(_env_file=None)
                self.assertTrue(settings.v2_auth_enabled)
                self.assertEqual(settings.v2_jwt_issuer, "test-issuer")
                self.assertEqual(settings.v2_jwt_audience, "test-audience")
                self.assertEqual(settings.v2_jwt_secret.get_secret_value(), "test-only-signing-key-with-at-least-32-bytes")

    def test_authentication_environment_overrides_file_across_old_and_new_names(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / ".env"
            for file_key, environment_key in (
                ("CAMMATE_JWT_ISSUER", "V2_JWT_ISSUER"),
                ("V2_JWT_ISSUER", "CAMMATE_JWT_ISSUER"),
            ):
                with self.subTest(environment_key=environment_key):
                    config.write_text(f"{file_key}=file-issuer\n")
                    with patch.dict("os.environ", {environment_key: "environment-issuer"}, clear=True):
                        self.assertEqual(Settings(_env_file=config).v2_jwt_issuer, "environment-issuer")

    def test_invalid_value_names_the_setting_and_how_to_fix_it(self):
        get_settings.cache_clear()
        with patch.dict("os.environ", {"PORT": "99999", "LOG_LEVEL": "LOUD"}):
            with self.assertRaises(ConfigError) as caught:
                get_settings()
        get_settings.cache_clear()
        message = str(caught.exception)
        self.assertIn("PORT", message)
        self.assertIn("LOG_LEVEL", message)
        self.assertIn(".env", message)

    def test_unwritable_data_dir_gives_an_actionable_message(self):
        get_settings.cache_clear()
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "not-a-folder"
            blocker.write_text("file")
            with patch.dict("os.environ", {"DATA_DIR": str(blocker / "data")}):
                with self.assertRaises(ConfigError) as caught:
                    get_settings()
        get_settings.cache_clear()
        self.assertIn("DATA_DIR", str(caught.exception))

    def test_optional_features_accept_cammate_names_and_the_older_v2_names(self):
        zone = {"CAMMATE_ZONE_CONFIG": "zones.json"}
        for name in ("CAMMATE_TRACKING_ENABLED", "V2_TRACKING_ENABLED"):
            with self.subTest(name=name), patch.dict("os.environ", {name: "true", **zone}, clear=True):
                self.assertTrue(Settings(_env_file=None).v2_tracking_enabled)
        for name in ("CAMMATE_ENROLLED_FACE_MIN_SIZE", "V2_FACE_MIN_SIZE"):
            with self.subTest(name=name), patch.dict("os.environ", {name: "90"}, clear=True):
                self.assertEqual(Settings(_env_file=None).v2_face_min_size, 90)
        with patch.dict("os.environ", {"FACE_MIN_SIZE": "55"}, clear=True):
            settings = Settings(_env_file=None)
            self.assertEqual((settings.face_min_size, settings.v2_face_min_size), (55, 80))

    def test_database_url_accepts_current_and_legacy_names_and_rejects_non_postgres(self):
        url = "postgresql://role:secret@localhost:5432/postgres"
        for name in ("CAMMATE_POSTGRES_ADMIN_DSN", "V2_POSTGRES_DSN"):
            with self.subTest(name=name), patch.dict("os.environ", {name: url}, clear=True):
                self.assertEqual(Settings(_env_file=None).postgres_admin_dsn.get_secret_value(), url)
        with patch.dict("os.environ", {"CAMMATE_POSTGRES_ADMIN_DSN": "sqlite:///monitor.db"}, clear=True):
            with self.assertRaises(ValueError):
                Settings(_env_file=None)


class SetupUserTests(unittest.TestCase):
    def test_credentials_replace_only_their_own_lines_and_keep_permissions(self):
        from core.auth import hash_login_password, verify_login_password
        from tools.setup_user import write_credentials

        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / ".env"
            config.write_text("PORT=9000\nCAMMATE_LOGIN_PASSWORD_HASH=old\n")
            config.chmod(0o600)
            write_credentials(config, "operator", hash_login_password("a long enough password"))
            values = dict(line.split("=", 1) for line in config.read_text().splitlines())
            self.assertEqual(values["PORT"], "9000")
            self.assertEqual(values["CAMMATE_LOGIN_USERNAME"].strip("'\""), "operator")
            self.assertTrue(verify_login_password("a long enough password",
                                                  values["CAMMATE_LOGIN_PASSWORD_HASH"].strip("'\"")))
            self.assertEqual(config.stat().st_mode & 0o777, 0o600)
            self.assertEqual([path.name for path in Path(folder).iterdir()], [".env"])


class LoggingSetupTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = logging.getLogger()
        self.original_level, self.original_handlers = root.level, list(root.handlers)
        self.addCleanup(self.restore_logging)

    def restore_logging(self):
        root = logging.getLogger()
        for handler in list(root.handlers):
            if handler not in self.original_handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(self.original_level)

    def settings(self, **overrides):
        return Settings(_env_file=None, log_dir=Path(self.folder.name) / "logs", **overrides)

    def test_lines_have_iso_timestamp_level_module_and_message(self):
        setup_logging(self.settings())
        logging.getLogger("checker").warning("disk almost full")
        logging.getLogger("checker").critical("cannot continue")
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = (Path(self.folder.name) / "logs" / LOG_FILE_NAME).read_text()
        self.assertRegex(text, r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} WARN  \[checker\] disk almost full")
        self.assertRegex(text, r"FATAL \[checker\] cannot continue")

    def test_file_rotates_at_the_configured_size_and_keeps_the_configured_backups(self):
        with patch("sys.stderr", io.StringIO()):  # keep the huge test lines off the real console
            setup_logging(self.settings(log_max_mb=1, log_backup_count=2))
            for _ in range(6):
                logging.getLogger("checker").error("x" * 400_000)
        names = sorted(path.name for path in (Path(self.folder.name) / "logs").iterdir())
        self.assertEqual(names, [LOG_FILE_NAME, f"{LOG_FILE_NAME}.1", f"{LOG_FILE_NAME}.2"])

    def test_repeated_setup_does_not_duplicate_lines(self):
        for _ in range(3):
            setup_logging(self.settings())
        logging.getLogger("checker").error("only once")
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = (Path(self.folder.name) / "logs" / LOG_FILE_NAME).read_text()
        self.assertEqual(len(re.findall("only once", text)), 1)

    def test_unwritable_log_dir_falls_back_to_console_only(self):
        blocker = Path(self.folder.name) / "blocker"
        blocker.write_text("file")
        with self.assertLogs("app", "WARNING") as captured:
            setup_logging(Settings(_env_file=None, log_dir=blocker / "logs"))
        self.assertIn("console only", captured.output[0])


if __name__ == "__main__":
    unittest.main()
