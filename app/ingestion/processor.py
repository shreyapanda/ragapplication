import os
import sys
import uuid
import json
import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings

logger = logging.getLogger("enterprise-ingestion-service")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

from app.logfire import logfire
from app.services.retrieval.embeddings import embed_texts, get_embedding_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

# Local folder where parsed + chunked JSON metadata is saved (replaces GCS processed bucket)
PROCESSED_DATA_DIR = "processed_data"

logger.info("Using Qdrant URL: %s", settings.QDRANT_URL)
logger.info("Using Qdrant collection: %s", settings.QDRANT_COLLECTION)

qdrant_client = None

def get_qdrant_client():
    global qdrant_client
    if qdrant_client is not None:
        return qdrant_client

    if not settings.QDRANT_URL:
        logger.error("QDRANT_URL is not configured. Set QDRANT_URL or QDRANT_CLUSTER_ENDPOINT.")
        raise RuntimeError("Qdrant endpoint not configured")

    if not settings.QDRANT_COLLECTION:
        logger.error(
            "QDRANT_COLLECTION is not configured. Set QDRANT_COLLECTION or QDRANT_COLLECTION_NAME."
        )
        raise RuntimeError("Qdrant collection not configured")

    try:
        qdrant_kwargs = {
            "url": settings.QDRANT_URL,
            "api_key": settings.QDRANT_API_KEY,
            "check_compatibility": False,
        }
        if settings.QDRANT_PREFIX:
            qdrant_kwargs["prefix"] = settings.QDRANT_PREFIX
            logger.info("Using Qdrant prefix: %s", settings.QDRANT_PREFIX)

        if settings.QDRANT_URL.startswith(("http://", "https://")):
            qdrant_kwargs["port"] = None
            logger.info("Using full Qdrant URL, disabling default port override.")

        qdrant_client = QdrantClient(**qdrant_kwargs)
        logger.info("Initialized Qdrant client successfully.")
        return qdrant_client
    except Exception as exc:
        logger.exception(
            "Unable to initialize Qdrant client for URL %s: %s",
            settings.QDRANT_URL,
            exc,
        )
        raise


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """Parse → chunk → save locally → embed → index in Qdrant."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office
                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)
            if not chunks:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")

            # 4. Embed and index in Qdrant
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                        },
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]

                get_qdrant_client().upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                )
                logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.")

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to drop and recreate the Qdrant collection before ingestion.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):

        client = get_qdrant_client()

        # Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                try:
                    if client.collection_exists(settings.QDRANT_COLLECTION):
                        client.delete_collection(settings.QDRANT_COLLECTION)
                        logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")
                except Exception as exc:
                    logfire.error(
                        "Failed to check or delete collection '%s': %s",
                        settings.QDRANT_COLLECTION,
                        exc,
                    )
                    raise

        # Recreate collection — dimension resolved at runtime after embedding model probe
        try:
            collection_exists = client.collection_exists(settings.QDRANT_COLLECTION)
        except Exception as exc:
            logfire.warning(
                "Could not verify collection existence for '%s'. "
                "Attempting to create it anyway. Check Qdrant endpoint/prefix if this fails.",
                settings.QDRANT_COLLECTION,
            )
            collection_exists = False

        if not collection_exists:
            dim = get_embedding_dim()
            try:
                client.create_collection(
                    collection_name=settings.QDRANT_COLLECTION,
                    vectors_config=models.VectorParams(
                        size=dim,
                        distance=models.Distance.COSINE,
                    ),
                )
                logfire.info(
                    f"Created collection '{settings.QDRANT_COLLECTION}' "
                    f"({dim}-dim, Cosine)."
                )
            except Exception as exc:
                logfire.error(
                    "Failed to create collection '%s': %s",
                    settings.QDRANT_COLLECTION,
                    exc,
                )
                raise

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")
