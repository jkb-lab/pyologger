"""Media-Datasets folder conventions shared by the video-analysis steps (V1, V3, ...).

<local_private_media>/<DatasetID>/<media folder>/
    02_processed-video/   renamed clips: <DepStartDate>_<AnimalID>_<CamID>_<YYYY-MM-DD>_<HH-MM-SS>_<HH-MM-SS>.mp4
    03_annotated-video/   per-clip outputs of the video-analysis steps
Single-animal clips live in that animal's deployment media folder (e.g. 2026-11-22_apfo-002_media); multi-animal
clips live in a group media folder named by the group's first deployment date and species code.
"""
from __future__ import annotations

from pathlib import Path

PROCESSED_VIDEO_DIR = "02_processed-video"
ANNOTATED_VIDEO_DIR = "03_annotated-video"
VIDEO_SUFFIXES = {".mp4", ".mov"}


def annotated_dir_for(video: Path) -> Path:
    if video.parent.name != PROCESSED_VIDEO_DIR:
        raise ValueError(f"{video} is not inside a {PROCESSED_VIDEO_DIR}/ folder")
    return video.parent.parent / ANNOTATED_VIDEO_DIR


def videos_for_run(media_dir: Path, videos: list[str] | None) -> list[Path]:
    """The named clips in ``media_dir``/02_processed-video, or every video there when ``videos`` is empty."""
    src = media_dir / PROCESSED_VIDEO_DIR
    if not src.is_dir():
        raise FileNotFoundError(f"missing {src}")
    if videos:
        paths = [src / v for v in videos]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"videos not found: {missing}")
        return paths
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith("."))
    if not paths:
        raise FileNotFoundError(f"no videos in {src}")
    return paths
