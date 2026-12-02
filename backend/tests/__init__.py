"""Keep the tests away from the real installation.

Importing the application writes logs and creates folders from the configured LOG_DIR and DATA_DIR. Point both at a
throwaway folder first, so simulated failures never land in the real logs/app.log or the real data directory.
Run with: python -m unittest discover -s tests -t .
"""
import atexit
import os
import shutil
import tempfile

_FOLDER = tempfile.mkdtemp(prefix="cammate-tests-")
os.environ["LOG_DIR"] = os.path.join(_FOLDER, "logs")
os.environ["DATA_DIR"] = os.path.join(_FOLDER, "data")
atexit.register(shutil.rmtree, _FOLDER, ignore_errors=True)
