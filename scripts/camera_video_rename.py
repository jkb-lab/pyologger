#!/usr/bin/env python3
"""Rename, convert, keyword-tag and time-stamp camera videos into the Media-Datasets convention.

Clock sources (--clock):
  nikon-anchor   Nikon maker-note DateTimeOriginal (recording start, naive camera clock) shifted so that the anchor
                 video shows --anchor-clock at --anchor-video-sec (a trusted watch, deployment local time). The camera's
                 own zone setting is irrelevant. For later card dumps whose folder lacks the anchor video, pass the
                 anchor-derived correction with --clock-shift instead (NK-01: +19:43:43 from DSC_0445, re-checked
                 2026-12-15 against watch-timed dive-log events on 11-25, 12-02 and 12-08: within ~10 s).
  quicktime-utc  QuickTime CreateDate, which phones (iPhone camera, TimeStamp Camera app) write as the recording start
                 in UTC; converted to --tz. Verified against TimeStamp Camera's burned-in stamp (2026-11-22).
  filename       recording start from YYYYMMDD-HHMMSS in the file name, kept as the camera clock (animal-borne
                 cameras, e.g. CC-35 "Camera 135-20261202-093155-011-00001.mov"; their QuickTime headers are
                 unreliable, so duration and codec come from ffprobe). Verified against CC-35's burned-in stamp.

Steps (each opt-in except the dry run; originals are never touched, existing outputs never overwritten):
  (always)  print the table and write <dest>/00_metadata/<CamID>_proposed_names.csv
  --apply   faststart mp4 copies in <dest>/02_processed-video (video stream copy; HEVC is re-encoded to H.264 so OpenCV
            can read it for video analysis; PCM audio -> AAC)
  --repair FPS  with --apply, for cameras with broken timestamps (e.g. CC-35: non-monotonic DTS, variable frame rate,
            empty QuickTime header): rebuild timestamps (+genpts+discardcorrupt, stream copy to a temp mkv), then
            re-encode to constant FPS H.264 (crf 20, keyframe every 2 s) + AAC, as in the Media-Datasets notes
  --stamp   burned-in local date-time stamp, re-encoded copies in <dest>/02_processed-video_<TzCity>-stamp
            (ffmpeg here has no drawtext, so the per-second stamp images are drawn with PIL and overlaid)
  --tag     Adobe-Bridge-style keywords (XMP dc:Subject + lr:HierarchicalSubject, same scheme as the mile/oror/caca
            processed videos) and correct local-time XMP + QuickTime dates on every mp4 in both output folders;
            XMP-exif:DateTimeOriginal + XMP-photoshop:DateCreated are the local time with the America/Los_Angeles
            offset (Immich house rule);
            needs --place, --location and --organisms (the animals in these clips; "none" for no animals);
            also sets the Finder "Created" date (SetFile) to the clip start

<dest> (--dest, default: the nearest ancestor folder of the videos ending in "_media") names the outputs:
  <DepStartDate>_<AnimalID>_<CamID>_<YYYY-MM-DD>_<HH-MM-SS start>_<HH-MM-SS end>.mp4
  where <DepStartDate>_<AnimalID> is the first two parts of the dest folder name: a single animal's deployment
  (2026-11-22_apfo-002_media) or a multi-animal group folder (2026-11-22_apfo_media). Its parent is the dataset folder
  used in the Datasets| keyword.

Examples (Penguin Ranch 2026):
  python3 camera_video_rename.py ".../2026-11-22_apfo-002_media/NK-01" --cam NK-01 --clock nikon-anchor \\
      --anchor DSC_0445.MOV --anchor-video-sec 8 --anchor-clock "2026-11-23 15:32:30" --tz Antarctica/McMurdo \\
      --apply --stamp --tag --place PenguinRanch_Antarctica --location wild --organisms apfo-002
  python3 camera_video_rename.py ".../2026-11-22_apfo-002_media/IP-01" --cam IP-01 --clock quicktime-utc \\
      --tz Antarctica/McMurdo --files TC_00019.MOV TC_00028.MOV --dest ".../2026-11-22_apfo_media" \\
      --apply --tag --place PenguinRanch_Antarctica --location wild --organisms apfo-002 apfo-003
  python3 camera_video_rename.py ".../2026-11-22_apfo_media/01_raw-video/CC-35_2026-12-02" --cam CC-35 \
      --clock filename --ext .mov --tz Antarctica/McMurdo --dest ".../2026-12-02_apfo-005_media" \
      --apply --repair 30 --tag --place PenguinRanch_Antarctica --location wild --organisms apfo-005
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont

STAMP_FONT = "/System/Library/Fonts/Menlo.ttc"
# House rule (Immich): XMP-exif:DateTimeOriginal (Immich's first-choice date) and XMP-photoshop:DateCreated hold the
# local (deployment --tz) wall-clock time labelled with this zone's offset, deliberately "wrong", so Immich shows the
# filename time uniformly across deployments (as in the oror and apfo-001 processed videos). QuickTime/Keys/XMP-xmp
# dates carry the real time.
DATE_CREATED_TZ = ZoneInfo("America/Los_Angeles")


def media_root(folder: Path) -> Path:
    for p in [folder, *folder.parents]:
        if p.name.endswith("_media"):
            return p
    sys.exit(f"no ancestor folder ending in '_media' above {folder}")


def probe_filename(files: list[Path]) -> dict[Path, tuple[datetime, float, str]]:
    """Recording start from YYYYMMDD-HHMMSS in the name (camera clock); duration and codec from ffprobe."""
    info = {}
    for f in files:
        m = re.search(r"(\d{8})-(\d{6})", f.name)
        if not m:
            sys.exit(f"{f.name}: no YYYYMMDD-HHMMSS in the file name")
        out = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                                  "format=duration:stream=codec_name", "-of", "json", str(f)]))
        info[f] = (datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S"), float(out["format"]["duration"]),
                   out["streams"][0]["codec_name"])
    return info


def probe(files: list[Path], clock: str, tz: ZoneInfo | None) -> dict[Path, tuple[datetime, float, str]]:
    """Recording start (naive; camera clock for nikon-anchor and filename, local --tz time for quicktime-utc),
    duration (s) and video codec id, per file."""
    if clock == "filename":
        return probe_filename(files)
    tag = "-Nikon:DateTimeOriginal" if clock == "nikon-anchor" else "-QuickTime:CreateDate"
    out = subprocess.check_output(["exiftool", "-j", "-n", tag, "-QuickTime:Duration", "-QuickTime:CompressorID",
                                   *map(str, files)], text=True)
    info = {}
    for rec in json.loads(out):
        f = Path(rec["SourceFile"])
        key = "DateTimeOriginal" if clock == "nikon-anchor" else "CreateDate"
        if key not in rec or "Duration" not in rec or "CompressorID" not in rec:
            sys.exit(f"{f.name}: missing {key}, Duration or CompressorID in metadata: {rec}")
        t = datetime.strptime(rec[key], "%Y:%m:%d %H:%M:%S")
        if clock == "quicktime-utc":
            t = t.replace(tzinfo=timezone.utc).astimezone(tz).replace(tzinfo=None)
        info[f] = (t, float(rec["Duration"]), rec["CompressorID"])
    return info


def run_ffmpeg(args: list[str], dst: Path) -> None:
    """Write to a .partial file and rename on success, so an interrupted run never leaves a 'done' output."""
    tmp = dst.with_name(dst.stem + ".partial.mp4")
    tmp.unlink(missing_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "warning", "-stats", *args, "-movflags", "+faststart", str(tmp)], check=True)
    tmp.rename(dst)


def repair_to_mp4(src: Path, dst: Path, fps: int) -> None:
    """Rebuild timestamps, then re-encode at constant fps (Media-Datasets 'fix video' recipe)."""
    with tempfile.TemporaryDirectory(prefix=".repair_", dir=dst.parent) as td:
        mkv = Path(td) / "regen.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-err_detect", "ignore_err", "-fflags", "+genpts+discardcorrupt",
                        "-analyzeduration", "200M", "-probesize", "200M", "-i", str(src), "-map", "0:v:0",
                        "-map", "0:a:0?", "-c", "copy", str(mkv)], check=True)
        run_ffmpeg(["-i", str(mkv), "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
                    "-fps_mode", "cfr", "-r", str(fps), "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-g", str(2 * fps), "-keyint_min", str(2 * fps), "-sc_threshold", "0",
                    "-c:a", "aac", "-b:a", "160k"], dst)


def stamp_images(start: datetime, dur: float, label: str, height: int, out_dir: Path) -> None:
    """One transparent PNG per second of video: frame k is shown for video time [k, k+1)."""
    font = ImageFont.truetype(STAMP_FONT, size=round(height * 0.042))
    pad = round(height * 0.012)
    l, t, r, b = font.getbbox(f"{start:%Y-%m-%d %H:%M:%S} {label}")
    size = (r - l + 2 * pad, b - t + 2 * pad)
    for k in range(int(dur) + 2):
        im = Image.new("RGBA", size, (0, 0, 0, 150))
        ImageDraw.Draw(im).text((pad - l, pad - t), f"{start + timedelta(seconds=k):%Y-%m-%d %H:%M:%S} {label}",
                                font=font, fill=(255, 255, 255, 255))
        im.save(out_dir / f"{k:05d}.png")


def exif_dt(t: datetime, tz: ZoneInfo) -> str:
    return t.replace(tzinfo=tz).isoformat(sep=" ").replace("-", ":", 2)                  # 2026:11:23 15:11:19+13:00


def tag(files: list[Path], starts: dict[str, datetime], tz: ZoneInfo, subject: list[str], hier: list[str]) -> None:
    for f in files:
        dt = exif_dt(starts[f.name], tz)
        subprocess.run(["exiftool", "-q", "-overwrite_original", "-api", "QuickTimeUTC=1",
                        "-XMP-dc:Subject=", *[f"-XMP-dc:Subject={s}" for s in subject],
                        "-XMP-lr:HierarchicalSubject=", *[f"-XMP-lr:HierarchicalSubject={h}" for h in hier],
                        *[f"-{t}={exif_dt(starts[f.name], DATE_CREATED_TZ)}"
                          for t in ("XMP-exif:DateTimeOriginal", "XMP-photoshop:DateCreated")],
                        *[f"-{t}={dt}" for t in ("XMP-xmp:CreateDate", "XMP-xmp:ModifyDate", "Keys:CreationDate",
                                                  "QuickTime:CreateDate", "QuickTime:ModifyDate",
                                                  "QuickTime:TrackCreateDate", "QuickTime:TrackModifyDate",
                                                  "QuickTime:MediaCreateDate", "QuickTime:MediaModifyDate")],
                        str(f)], check=True)
        subprocess.run(["SetFile", "-d", f"{starts[f.name]:%m/%d/%Y %H:%M:%S}", str(f)], check=True)
        print("tagged", f.parent.name + "/" + f.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="camera folder holding the original videos")
    ap.add_argument("--cam", required=True, help="camera ID, e.g. NK-01, IP-01")
    ap.add_argument("--clock", required=True, choices=["nikon-anchor", "quicktime-utc", "filename"])
    ap.add_argument("--anchor", help="nikon-anchor: video filename that shows the trusted clock")
    ap.add_argument("--anchor-video-sec", type=float, help="nikon-anchor: seconds into the anchor video")
    ap.add_argument("--anchor-clock", help='nikon-anchor: clock reading, "YYYY-MM-DD HH:MM:SS" (local time)')
    ap.add_argument("--clock-shift", help='nikon-anchor: known camera-clock correction "[-]HH:MM:SS" (instead of '
                                          "--anchor*, e.g. from an earlier anchored run)")
    ap.add_argument("--tz", help="IANA zone of the deployment local time, e.g. Antarctica/McMurdo "
                                 "(required for quicktime-utc, --stamp and --tag)")
    ap.add_argument("--ext", default=".MOV")
    ap.add_argument("--files", nargs="+", help="only these files (names inside folder); default: every --ext file")
    ap.add_argument("--dest", help="destination media folder (default: ancestor *_media of folder)")
    ap.add_argument("--apply", action="store_true", help="create the renamed mp4 copies")
    ap.add_argument("--repair", type=int, metavar="FPS",
                    help="with --apply: rebuild timestamps and re-encode at this constant frame rate")
    ap.add_argument("--stamp", action="store_true", help="create time-stamped copies (needs --apply outputs)")
    ap.add_argument("--tag", action="store_true", help="write keywords and dates into the output mp4s")
    ap.add_argument("--place", help="Places| keyword, e.g. PenguinRanch_Antarctica")
    ap.add_argument("--location", help="Location| keyword, e.g. wild or pool")
    ap.add_argument("--organisms", nargs="+", help='Animals| keywords: organism IDs in the clips, or "none"')
    o = ap.parse_args()
    if o.clock == "nikon-anchor" and not o.clock_shift and not (o.anchor and o.anchor_video_sec is not None
                                                                  and o.anchor_clock):
        ap.error("--clock nikon-anchor needs --clock-shift, or --anchor, --anchor-video-sec and --anchor-clock")
    if (o.clock == "quicktime-utc" or o.stamp or o.tag) and not o.tz:
        ap.error("--tz is required for quicktime-utc, --stamp and --tag")
    if o.repair and not o.apply:
        ap.error("--repair only applies with --apply")
    if o.tag and not (o.place and o.location and o.organisms):
        ap.error("--tag needs --place, --location and --organisms")

    folder = Path(o.folder).resolve()
    media = Path(o.dest).resolve() if o.dest else media_root(folder)
    if not media.name.endswith("_media"):
        sys.exit(f"--dest {media} must be a *_media folder")
    dep = "_".join(media.name.split("_")[:2])                       # 2026-11-22_apfo-002 or 2026-11-22_apfo
    tz = ZoneInfo(o.tz) if o.tz else None

    if o.files:
        vids = [folder / f for f in o.files]
        missing = [str(v) for v in vids if not v.is_file()]
        if missing:
            sys.exit(f"not found: {missing}")
    else:
        vids = sorted(p for p in folder.iterdir() if p.suffix.upper() == o.ext.upper() and not p.name.startswith("."))
    if not vids:
        sys.exit(f"no {o.ext} files in {folder}")
    info = probe(vids, o.clock, tz)

    shift = timedelta(0)
    if o.clock == "nikon-anchor" and o.clock_shift:
        sign = -1 if o.clock_shift.startswith("-") else 1
        h, m, sec = (int(x) for x in o.clock_shift.lstrip("+-").split(":"))
        shift = sign * timedelta(hours=h, minutes=m, seconds=sec)
        print(f"camera-clock correction {o.clock_shift} (given)")
    elif o.clock == "nikon-anchor":
        a = folder / o.anchor
        if a not in info:
            sys.exit(f"anchor {o.anchor} not found in {folder} (it must be among the processed files)")
        if not 0 <= o.anchor_video_sec <= info[a][1]:
            sys.exit(f"--anchor-video-sec {o.anchor_video_sec} is outside {o.anchor} (duration {info[a][1]:.1f}s)")
        true_start = datetime.strptime(o.anchor_clock, "%Y-%m-%d %H:%M:%S") - timedelta(seconds=o.anchor_video_sec)
        shift = true_start - info[a][0]
        print(f"anchor {o.anchor}: camera start {info[a][0]}  true start {true_start}  "
              f"camera-clock correction {'+' if shift >= timedelta(0) else '-'}{abs(shift)}")

    rows, prev_end = [], None
    for p in sorted(vids, key=lambda v: info[v][0]):
        cam_start, dur, codec = info[p]
        s = cam_start + shift
        e = s + timedelta(seconds=round(dur))
        name = f"{dep}_{o.cam}_{s:%Y-%m-%d}_{s:%H-%M-%S}_{e:%H-%M-%S}.mp4"
        warn = "OVERLAPS previous clip" if prev_end and s < prev_end else ""
        rows.append(dict(original=p.name, proposed=name, clock=o.clock, camera_start=f"{cam_start:%Y-%m-%d %H:%M:%S}",
                         start=f"{s:%Y-%m-%d %H:%M:%S}", end=f"{e:%Y-%m-%d %H:%M:%S}", duration_s=round(dur, 2),
                         codec=codec, size_mb=round(p.stat().st_size / 1e6, 1), clock_shift=str(shift), warning=warn))
        prev_end = e
        print(f"{p.name}  {s:%Y-%m-%d %H:%M:%S} -> {e:%H:%M:%S}  ({dur:7.1f}s {codec})  {name} {warn}")

    if not media.is_dir():
        if o.apply:
            media.mkdir()
        else:
            print(f"{media} does not exist yet; it is created by --apply (proposed-names CSV written then)")
            return
    meta = media / "00_metadata"
    meta.mkdir(exist_ok=True)
    csv_path = meta / f"{o.cam}_proposed_names.csv"
    if csv_path.exists():   # several runs (e.g. different --files subsets) into one dest: merge by original name
        with open(csv_path, newline="") as fh:
            old = {r["original"]: r for r in csv.DictReader(fh)}
        old.update({r["original"]: r for r in rows})
        all_rows = sorted(old.values(), key=lambda r: r["start"])
    else:
        all_rows = rows
    fields = list(rows[0].keys())
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", csv_path)

    starts = {r["proposed"]: datetime.strptime(r["start"], "%Y-%m-%d %H:%M:%S") for r in rows}
    out = media / "02_processed-video"
    if o.apply:
        out.mkdir(exist_ok=True)
        for r in rows:
            dst = out / r["proposed"]
            if dst.exists():
                print("exists, skipping", dst.name)
                continue
            if o.repair:
                repair_to_mp4(folder / r["original"], dst, o.repair)
                print("made (repaired)", dst.name)
                continue
            vcodec = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"] \
                if r["codec"].startswith(("hvc", "hev")) else ["-c:v", "copy"]
            # first audio track only: iPhones add an Apple spatial-audio (APAC) track that ffmpeg cannot decode
            run_ffmpeg(["-i", str(folder / r["original"]), "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
                        *vcodec, "-c:a", "aac", "-b:a", "160k"], dst)
            print("made", dst.name)

    stamped = media / f"02_processed-video_{o.tz.split('/')[-1]}-stamp" if o.tz else None
    if o.stamp:
        stamped.mkdir(exist_ok=True)
        for r in rows:
            src, dst = out / r["proposed"], stamped / r["proposed"]
            if not src.exists():
                sys.exit(f"{src} missing: run with --apply first")
            if dst.exists():
                print("exists, skipping", dst.parent.name + "/" + dst.name)
                continue
            s = starts[r["proposed"]]
            height = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                                  "stream=height", "-of", "csv=p=0", str(src)], text=True))
            with tempfile.TemporaryDirectory() as td:
                stamp_images(s, r["duration_s"], s.replace(tzinfo=tz).tzname(), height, Path(td))
                margin = round(height * 0.02)
                run_ffmpeg(["-i", str(src), "-framerate", "1", "-i", f"{td}/%05d.png",
                            "-filter_complex", f"[0:v][1:v]overlay=x={margin}:y=main_h-overlay_h-{margin}"
                                               f":eof_action=repeat:shortest=1[v]",
                            "-map", "[v]", "-map", "0:a?", "-map_metadata", "-1",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-c:a", "copy"], dst)
            print("made", dst.parent.name + "/" + dst.name)

    if o.tag:
        organisms = [] if o.organisms == ["none"] else o.organisms
        cam_prefix = o.cam.split("-")[0]
        subject = [o.location, o.place, dep, o.cam, *organisms]
        hier = [f"Location|{o.location}", f"Places|{o.place}", f"Datasets|{media.parent.name}|{dep}",
                f"Cameras|{cam_prefix}|{o.cam}", *[f"Animals|{oid.split('-')[0]}|{oid}" for oid in organisms]]
        for d in (out, stamped):
            files = [d / r["proposed"] for r in rows if (d / r["proposed"]).exists()]
            tag(files, starts, tz, subject, hier)


if __name__ == "__main__":
    main()
