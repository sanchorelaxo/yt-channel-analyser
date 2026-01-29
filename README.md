# YouTube Channel Analyser

Automated pipeline for monitoring YouTube channels, fetching transcripts, and performing cross-narrative analysis using local LLM (Ollama).

## Overview

This tool:
1. **Monitors** specified YouTube channels for new long-form videos
2. **Fetches** transcripts via the ytscribe.ai API
3. **Analyzes** narratives across multiple transcripts using Ollama
4. **Archives** processed transcripts with configurable retention

## Requirements

- Python 3.10+
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) (`pip install yt-dlp`)
- [Ollama](https://ollama.ai) with a model installed (e.g., `ollama pull llama3.1`)
- [ytscribe.ai](https://ytscribe.ai) API key
- PyYAML (`pip install pyyaml`)

## Optimizing Ollama Performance

For best performance, configure Ollama with these environment variables via systemd:

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo vim /etc/systemd/system/ollama.service.d/override.conf
```

Add the following content:

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_NUM_THREADS=16"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_GPU_LAYERS=99"
```

Then reload and restart:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

### Settings Explained

| Variable | Value | Effect |
|----------|-------|--------|
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep model in memory indefinitely (no reload delay) |
| `OLLAMA_NUM_THREADS` | `16` | CPU threads for inference (adjust to your core count) |
| `OLLAMA_FLASH_ATTENTION` | `1` | Enable flash attention for faster computation |
| `OLLAMA_GPU_LAYERS` | `99` | Offload all layers to GPU (requires NVIDIA GPU with CUDA) |

### Verify Configuration

```bash
# Check if model stays loaded
ollama ps

# Should show "UNTIL: Forever" after running a model
```

### Hardware Recommendations

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 16GB (7B models) | 32GB+ (13B+ models) |
| GPU VRAM | 8GB | 16GB+ |
| CPU | 8 cores | 12+ cores |

## Quick Start

```bash
# 1. Configure
cp config.yaml.example config.yaml
# Edit config.yaml with your API key and preferences

# 2. Add channels to monitor
echo "@ChannelHandle" >> channels.txt

# 3. Run channel monitor (fetches transcripts)
python3 channel_monitor.py --config config.yaml

# 4. Run narrative analysis
python3 narrative_analyzer.py --input-dir ./transcripts --model llama3.1:latest
```

## Scripts

### `channel_monitor.py`
Monitors channels and fetches transcripts. Designed for cron scheduling.

```bash
# Dry run (show what would be fetched)
python3 channel_monitor.py --config config.yaml --dry-run

# Full run
python3 channel_monitor.py --config config.yaml

# Force re-check all videos (ignore state)
python3 channel_monitor.py --config config.yaml --force-all
```

**Cron example (daily at 6 AM):**
```
0 6 * * * /usr/bin/python3 /path/to/channel_monitor.py --config /path/to/config.yaml >> /var/log/yt_monitor.log 2>&1
```

### `narrative_analyzer.py`
Analyzes transcripts using Ollama for narrative extraction and cross-comparison.

```bash
# Basic usage
python3 narrative_analyzer.py --input-dir ./transcripts

# With options
python3 narrative_analyzer.py \
  --input-dir ./transcripts \
  --output-dir ./analysis \
  --model llama3.1:latest \
  --workers 2 \
  --skip-interpretation
```

**Options:**
| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `llama3.1:latest` | Ollama model to use |
| `--workers` | `2` | Parallel processing threads |
| `--timeout` | `600` | Seconds per LLM request |
| `--max-chars` | `6000` | Max transcript chars sent to LLM |
| `--skip-interpretation` | off | Skip transcript correction step |
| `--batch-size` | `0` | Process in batches (0 = all at once) |

### `transcript_fetcher.py`
Standalone script to fetch a single transcript.

```bash
python3 transcript_fetcher.py --url "https://youtube.com/watch?v=VIDEO_ID" --api-key YOUR_KEY
```

## Configuration

`config.yaml`:
```yaml
api_key: "your_ytscribe_api_key"
channel_list: "./channels.txt"
output_dir: "./transcripts"
long_form_only: true
long_form_length_minutes: 10
videos_per_channel: 3
archives_dir: "./archives"
archives_lifespan_days: 30
ollama_host: "http://localhost:11434"
ollama_model: "llama3.1:latest"
```

## How the Analysis Works

The narrative analyzer performs a **4-stage LLM pipeline**:

### 1. Transcript Interpretation
Corrects auto-transcription errors from accents, patois, and misheard proper names by inferring from conversational context. This prevents downstream hallucination of incorrect entities.

### 2. Narrative Extraction
For each transcript, extracts:
- **Core narratives** with labels and summaries
- **Key entities** (people, organizations, locations)
- **Sentiment** and framing
- **Overall thesis**

### 3. Cross-Comparison
Analyzes all extracted narratives to identify:
- **Common themes** across sources
- **Consensus vs. divergence** on topics
- **Entity characterization** patterns
- **Contradictions and tensions**

### 4. Summary Generation
Produces a dense, ranked summary ordered by **thematic commonality** — topics mentioned by most sources appear first, with notation of which sources support each point.

## Output

Analysis produces:
- `narrative_analysis_YYYYMMDD_HHMMSS.md` — Human-readable report
- Optional JSON output with `--json-output` flag

## File Structure

```
yt-channel-analyser/
├── channel_monitor.py      # Cron-ready channel monitor
├── narrative_analyzer.py   # LLM narrative analysis
├── transcript_fetcher.py   # ytscribe.ai API client
├── config.yaml             # Configuration
├── channels.txt            # Channel handles to monitor
├── transcripts/            # Temporary transcript storage
├── archives/               # Archived transcripts
└── .yt_monitor_state.json  # Processing state (auto-generated)
```

## License

MIT
