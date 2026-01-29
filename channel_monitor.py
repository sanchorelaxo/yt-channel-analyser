#!/usr/bin/env python3
"""
YouTube Channel Monitor - Fetches new videos from channels and transcribes them.

CRON SYNTAX (daily at 6 AM):
    0 6 * * * /usr/bin/python3 /path/to/yt_channel_monitor.py --config /path/to/config.yaml

Configuration file (yt_channel_monitor_config.yaml) format:
    api_key: "yts__your_api_key_here"
    channel_list: "./yt-analyst_channel_list"
    output_dir: "./transcripts"
    long_form_only: true
    long_form_length_minutes: 10
    state_file: "./.yt_monitor_state.json"
"""

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_CONFIG = {
    "api_key": None,
    "channel_list": "./channels.txt",
    "output_dir": ".",
    "long_form_only": False,
    "long_form_length_minutes": 10,
    "videos_per_channel": 3,
    "state_file": "./.yt_monitor_state.json",
    "archives_dir": "./archives",
    "archives_lifespan_days": 30,
}


def load_config(config_path: Optional[str]) -> dict:
    """Load configuration from YAML file, falling back to defaults."""
    config = DEFAULT_CONFIG.copy()
    
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
            config.update(user_config)
    
    if not config["api_key"]:
        config["api_key"] = os.environ.get("YTSCRIBE_API_KEY")
    
    return config


def load_state(state_file: str) -> dict:
    """Load state from JSON file (last run time, processed videos).
    
    On first run (no state file), initializes last_run to yesterday
    so we only fetch recent videos, not entire channel history.
    """
    state_path = Path(state_file)
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    yesterday = (_dt.datetime.now() - _dt.timedelta(days=1)).strftime("%Y%m%d_%H%M%S")
    return {"last_run": yesterday, "processed_videos": [], "initialized": True}


def save_state(state_file: str, state: dict) -> None:
    """Save state to JSON file."""
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def archive_transcripts(transcripts_dir: Path, archives_dir: Path) -> int:
    """Move all transcripts from transcripts_dir to archives_dir.
    
    Returns number of files archived.
    """
    archives_dir.mkdir(parents=True, exist_ok=True)
    archived = 0
    
    for f in transcripts_dir.glob("*.txt"):
        dest = archives_dir / f.name
        try:
            f.rename(dest)
            archived += 1
        except Exception as e:
            print(f"  [WARN] Could not archive {f.name}: {e}", file=sys.stderr)
    
    return archived


def cleanup_old_archives(archives_dir: Path, lifespan_days: int) -> int:
    """Delete archived files older than lifespan_days.
    
    Returns number of files deleted.
    """
    if lifespan_days <= 0:
        return 0
    
    cutoff = _dt.datetime.now() - _dt.timedelta(days=lifespan_days)
    deleted = 0
    
    for f in archives_dir.glob("*.txt"):
        try:
            mtime = _dt.datetime.fromtimestamp(f.stat().st_mtime)
            if mtime < cutoff:
                f.unlink()
                deleted += 1
        except Exception as e:
            print(f"  [WARN] Could not delete {f.name}: {e}", file=sys.stderr)
    
    return deleted


def load_channel_list(channel_list_path: str) -> list[str]:
    """Load channel handles from the list file."""
    channels = []
    with open(channel_list_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                channels.append(line)
    return channels


def get_channel_videos(channel_handle: str, max_videos: int = 3) -> list[dict]:
    """
    Use yt-dlp to get recent videos from a channel.
    Returns list of dicts with: id, title, duration, upload_date, url
    
    Args:
        channel_handle: YouTube channel handle (e.g., @ChannelName)
        max_videos: Maximum number of most recent videos to fetch
    """
    channel_url = f"https://www.youtube.com/{channel_handle}/videos"
    
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-json",
        "--no-download",
        "--playlist-end", str(max_videos),
        channel_url,
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        print(f"  [WARN] Timeout fetching videos from {channel_handle}", file=sys.stderr)
        return []
    except FileNotFoundError:
        print("[ERROR] yt-dlp not found. Install with: pip install yt-dlp", file=sys.stderr)
        sys.exit(1)
    
    videos = []
    for line in result.stdout.strip().split("\n"):
        try:
            data = json.loads(line)
            video = {
                "id": data.get("id"),
                "title": data.get("title", "Unknown"),
                "duration": data.get("duration") or 0,
                "upload_date": data.get("upload_date"),
                "url": f"https://www.youtube.com/watch?v={data.get('id')}",
            }
            videos.append(video)
        except json.JSONDecodeError:
            continue
    
    return videos


def filter_videos(
    videos: list[dict],
    processed_ids: list[str],
    long_form_only: bool,
    long_form_length_minutes: int,
    since_date: Optional[str] = None,
) -> list[dict]:
    """Filter videos based on criteria including upload date."""
    filtered = []
    min_duration = long_form_length_minutes * 60 if long_form_only else 0
    
    for v in videos:
        if v["id"] in processed_ids:
            continue
        if long_form_only and (v["duration"] or 0) < min_duration:
            continue
        if since_date and v.get("upload_date"):
            if v["upload_date"] < since_date:
                continue
        filtered.append(v)
    
    return filtered


def fetch_transcript(video_url: str, api_key: str, output_dir: Path, run_timestamp: str) -> Optional[Path]:
    """
    Call transcript_fetcher.py to fetch and save transcript.
    Returns the output file path or None on failure.
    """
    script_dir = Path(__file__).parent
    transcript_script = script_dir / "transcript_fetcher.py"
    
    if not transcript_script.exists():
        print(f"[ERROR] transcript_fetcher.py not found at {transcript_script}", file=sys.stderr)
        return None
    
    cmd = [
        sys.executable,
        str(transcript_script),
        "--url", video_url,
        "--api-key", api_key,
        "--out-dir", str(output_dir),
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        
        if result.returncode == 0:
            output_path = result.stdout.strip()
            if output_path and Path(output_path).exists():
                return Path(output_path)
        else:
            print(f"  [WARN] Transcript fetch failed: {result.stderr.strip()}", file=sys.stderr)
    except subprocess.TimeoutExpired:
        print(f"  [WARN] Timeout fetching transcript for {video_url}", file=sys.stderr)
    except Exception as e:
        print(f"  [WARN] Error fetching transcript: {e}", file=sys.stderr)
    
    return None


def validate_output_files(output_dir: Path, run_timestamp: str, expected_count: int) -> bool:
    """Validate that output files were created with timestamps after run start."""
    run_dt = _dt.datetime.strptime(run_timestamp, "%Y%m%d_%H%M%S")
    
    txt_files = list(output_dir.glob("*.txt"))
    valid_files = []
    
    for f in txt_files:
        parts = f.stem.rsplit("_", 2)
        if len(parts) >= 2:
            try:
                file_ts = parts[-2] + "_" + parts[-1]
                file_dt = _dt.datetime.strptime(file_ts, "%Y%m%d_%H%M%S")
                if file_dt >= run_dt:
                    valid_files.append(f)
            except ValueError:
                continue
    
    print(f"\n[VALIDATION] Found {len(valid_files)} transcript files from this run (expected: {expected_count})")
    
    for f in valid_files:
        print(f"  - {f.name}")
    
    return len(valid_files) == expected_count


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Monitor YouTube channels for new videos and fetch transcripts"
    )
    parser.add_argument(
        "--config",
        default="./yt_channel_monitor_config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--api-key",
        help="YTScribe API key (overrides config/env)",
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory for transcripts (overrides config)",
    )
    parser.add_argument(
        "--long-form-only",
        action="store_true",
        default=None,
        help="Only process long-form videos",
    )
    parser.add_argument(
        "--long-form-length",
        type=int,
        help="Minimum video length in minutes for long-form (default: 10)",
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Process all videos regardless of last run time",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List videos that would be processed without fetching transcripts",
    )
    
    args = parser.parse_args(argv)
    
    config = load_config(args.config)
    
    if args.api_key:
        config["api_key"] = args.api_key
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.long_form_only is not None:
        config["long_form_only"] = args.long_form_only
    if args.long_form_length:
        config["long_form_length_minutes"] = args.long_form_length
    
    if not config["api_key"]:
        print("[ERROR] No API key provided. Use --api-key, config file, or YTSCRIBE_API_KEY env var.", file=sys.stderr)
        return 2
    
    channel_list_path = config["channel_list"]
    if not Path(channel_list_path).exists():
        print(f"[ERROR] Channel list not found: {channel_list_path}", file=sys.stderr)
        return 1
    
    run_timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[START] YouTube Channel Monitor - Run: {run_timestamp}")
    print(f"  Config: long_form_only={config['long_form_only']}, min_length={config['long_form_length_minutes']}min")
    
    state = load_state(config["state_file"])
    last_run = state.get("last_run")
    processed_ids = set(state.get("processed_videos", []))
    
    since_date = None
    if last_run and not args.force_all:
        since_dt = _dt.datetime.strptime(last_run, "%Y%m%d_%H%M%S")
        since_date = since_dt.strftime("%Y%m%d")
        if state.get("initialized"):
            print(f"  First run - checking for videos since yesterday: {last_run}")
        else:
            print(f"  Checking for videos since last run: {last_run}")
    else:
        print("  Checking recent videos (--force-all specified)")
    
    channels = load_channel_list(channel_list_path)
    print(f"  Channels to monitor: {len(channels)}")
    
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_videos_to_process = []
    
    for channel in channels:
        print(f"\n[CHANNEL] {channel}")
        videos = get_channel_videos(channel, config["videos_per_channel"])
        print(f"  Found {len(videos)} recent videos")
        
        filtered = filter_videos(
            videos,
            list(processed_ids),
            config["long_form_only"],
            config["long_form_length_minutes"],
            since_date,
        )
        print(f"  After filtering: {len(filtered)} new videos to process")
        
        for v in filtered:
            v["channel"] = channel
            all_videos_to_process.append(v)
    
    print(f"\n[SUMMARY] Total videos to process: {len(all_videos_to_process)}")
    
    if args.dry_run:
        print("\n[DRY RUN] Videos that would be processed:")
        for v in all_videos_to_process:
            dur_min = (v["duration"] or 0) // 60
            print(f"  - [{v['channel']}] {v['title']} ({dur_min}min) - {v['url']}")
        return 0
    
    successful = 0
    newly_processed = []
    
    for i, v in enumerate(all_videos_to_process, 1):
        dur_min = (v["duration"] or 0) // 60
        print(f"\n[{i}/{len(all_videos_to_process)}] Fetching transcript: {v['title'][:50]}... ({dur_min}min)")
        
        output_path = fetch_transcript(v["url"], config["api_key"], output_dir, run_timestamp)
        
        if output_path:
            print(f"  -> {output_path.name}")
            successful += 1
            newly_processed.append(v["id"])
        else:
            print(f"  -> FAILED")
        
        time.sleep(1)
    
    state["last_run"] = run_timestamp
    state["processed_videos"] = list(processed_ids | set(newly_processed))
    
    if len(state["processed_videos"]) > 1000:
        state["processed_videos"] = state["processed_videos"][-500:]
    
    save_state(config["state_file"], state)
    
    print(f"\n[COMPLETE] Processed {successful}/{len(all_videos_to_process)} videos")
    
    if successful > 0:
        validate_output_files(output_dir, run_timestamp, successful)
    
    archives_dir = Path(config["archives_dir"])
    lifespan_days = config.get("archives_lifespan_days", 30)
    
    archived = archive_transcripts(output_dir, archives_dir)
    if archived > 0:
        print(f"\n[ARCHIVE] Moved {archived} transcripts to {archives_dir}")
    
    deleted = cleanup_old_archives(archives_dir, lifespan_days)
    if deleted > 0:
        print(f"[CLEANUP] Deleted {deleted} archived files older than {lifespan_days} days")
    
    print("[END]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
