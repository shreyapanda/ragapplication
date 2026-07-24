import logging
import os
import importlib

logger = logging.getLogger("app.logfire")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DISABLE_LOGFIRE = os.getenv("DISABLE_LOGFIRE", "0").lower() in ("1", "true", "yes")
LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")
USE_LOGFIRE = (not DISABLE_LOGFIRE) and bool(LOGFIRE_TOKEN)


class NoOpSpan:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

class NoOpLogfire:
    def span(self, *args, **kwargs):
        return NoOpSpan()

    def info(self, *args, **kwargs):
        logger.info(*args, **kwargs)

    def warning(self, *args, **kwargs):
        logger.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        logger.error(*args, **kwargs)

    def configure(self, *args, **kwargs):
        return None
if not USE_LOGFIRE:
    reason = "DISABLE_LOGFIRE" if DISABLE_LOGFIRE else "missing LOGFIRE_TOKEN"
    logger.info("Logfire disabled (%s); using standard logging only.", reason)
    logfire = NoOpLogfire()
else:
    try:
        logfire = importlib.import_module("logfire")
        logger.info("Logfire SDK imported successfully.")
    except Exception as exc:
        logger.warning("Logfire SDK unavailable; continuing with standard logging: %s", exc)
        logfire = NoOpLogfire()
