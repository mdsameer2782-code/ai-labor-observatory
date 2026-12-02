
from pathlib import Path
import hashlib
import logging
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def calculate_checksum(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a dataset."""
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def download_dataset(url: str, filename: str) -> Path:
    """Download a public research dataset."""

    if Path(filename).name != filename:
        raise ValueError("Filename must not contain a directory.")

    destination = RAW_DATA_DIR / filename
    temporary_file = destination.with_suffix(
        destination.suffix + ".part"
    )

    logger.info("Downloading: %s", url)

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(15, 120)
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" in content_type:
                raise ValueError(
                    "Received a webpage instead of a dataset."
                )

            with temporary_file.open("wb") as file:
                for chunk in response.iter_content(
                    chunk_size=8192
                ):
                    if chunk:
                        file.write(chunk)

        if temporary_file.stat().st_size == 0:
            raise ValueError("Downloaded file is empty.")

        temporary_file.replace(destination)

    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    logger.info("Saved: %s", destination)
    logger.info("SHA-256: %s", calculate_checksum(destination))

    return destination


def list_raw_datasets():
    """Display available raw research datasets."""

    files = sorted(
        file for file in RAW_DATA_DIR.iterdir()
        if file.is_file() and not file.name.startswith(".")
    )

    if not files:
        logger.info("No raw datasets available.")
        return []

    for file in files:
        logger.info(
            "%s | %.2f KB",
            file.name,
            file.stat().st_size / 1024
        )

    return files


if __name__ == "__main__":
    list_raw_datasets()
