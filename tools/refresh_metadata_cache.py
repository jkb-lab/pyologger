"""Force-refresh the Notion metadata_snapshot.pkl cache used by workflows/00_load_data.py.

Run this while online (e.g. before a field trip with no internet access) so
DataReader.read_files can run offline against the cached snapshot instead of
hitting Notion. Mirrors the refresh branch of workflows/00_load_data.py
exactly (same Metadata()/map_database_relations()/atomic-write path), without
needing to flip that script's hardcoded `overwrite = False`.

Usage (from pyologger/, so the root .env and config.yaml resolve the same way
00_load_data.py expects):
    python3 tools/refresh_metadata_cache.py
"""
import json
import os
import pickle
import sys
import tempfile
from datetime import datetime

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pyologger.utils.folder_manager import load_configuration
from pyologger.load_data.metadata import Metadata


def atomic_write_bytes(path: str, data: bytes):
    dirpath = os.path.dirname(path)
    os.makedirs(dirpath, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dirpath, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = tmp.name
    os.replace(tmp_path, path)


def atomic_write_text(path: str, text: str):
    atomic_write_bytes(path, text.encode("utf-8"))


def main():
    config, data_dir, color_mapping_path, montage_path = load_configuration()

    metadata_dir = os.path.join(data_dir, "00_Metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    metadata_pickle_path = os.path.join(metadata_dir, "metadata_snapshot.pkl")

    relations_map_dir = config["paths"].get("local_repo_path", metadata_dir)
    os.makedirs(relations_map_dir, exist_ok=True)
    relations_map_path = os.path.join(relations_map_dir, "relations_map.json")

    print("🔄 Pulling fresh metadata from Notion...")
    metadata = Metadata()
    metadata.map_database_relations()
    relations_map = metadata.relations_map

    atomic_write_text(relations_map_path, json.dumps(relations_map, indent=4))
    print(f"✅ Relations map saved at: {relations_map_path}")

    # Strip live client / transient runtime caches before pickling, same as 00_load_data.py.
    metadata.notion = None
    if hasattr(metadata, "data_source_cache"):
        metadata.data_source_cache = {}

    snapshot_meta = {
        "notion_version": getattr(metadata, "notion_version", None),
        "created_at": datetime.now().isoformat(),
        "class": "Metadata",
    }
    payload = {"snapshot_meta": snapshot_meta, "metadata_obj": metadata}

    atomic_write_bytes(metadata_pickle_path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"✅ Metadata snapshot refreshed at: {metadata_pickle_path}")

    counts = {
        db_name: (df.shape[0] if df is not None else 0)
        for db_name, df in metadata.metadata.items()
    }
    print("[Metadata tables] row counts:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
