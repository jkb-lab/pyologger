"""A pickled Metadata (metadata_snapshot.pkl) must never carry the Notion API token."""
import pickle

import pandas as pd

from pyologger.load_data.metadata import Metadata

FAKE_TOKEN = "ntn_" + "x" * 40


def _metadata_with_token() -> Metadata:
    md = Metadata.__new__(Metadata)  # skip __init__: no Notion access in tests
    md.notion_version = "2025-09-03"
    md.notion_token = FAKE_TOKEN
    md.notion = object()
    md.metadata = {"deployment_DB": pd.DataFrame({"Deployment ID": ["2024-01-01_test-001"]})}
    return md


def test_pickle_drops_token_and_client() -> None:
    md = _metadata_with_token()
    raw = pickle.dumps({"snapshot_meta": {}, "metadata_obj": md}, protocol=pickle.HIGHEST_PROTOCOL)
    assert FAKE_TOKEN.encode() not in raw
    back = pickle.loads(raw)["metadata_obj"]
    assert back.notion_token == ""
    assert back.notion is None
    assert back.metadata["deployment_DB"].equals(md.metadata["deployment_DB"])


def test_pickling_leaves_live_object_usable() -> None:
    md = _metadata_with_token()
    pickle.dumps(md)
    assert md.notion_token == FAKE_TOKEN
