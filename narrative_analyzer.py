#!/usr/bin/env python3
"""
YouTube Narrative Analyzer - Cross-compare transcripts and extract common themes.

This script performs:
1. Transcript interpretation/correction (accents, patois, proper names)
2. Cross-comparison of narratives
3. Thematic collation and overlap detection
4. Dense summary generation ordered by thematic commonality

Usage:
    python yt_narrative_analyzer.py --input-dir ./transcripts --output ./narrative_analysis.md
    python yt_narrative_analyzer.py --input-dir ./transcripts --api-key $OPENAI_API_KEY
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import requests as _requests


INTERPRETATION_PROMPT = """You are a transcript correction specialist. The following is an auto-generated YouTube transcript that may contain errors from:
- Accents and regional dialects (patois)
- Misheard proper names (people, places, organizations)
- Technical terms or jargon
- Homophones and similar-sounding words

Your task:
1. Read the transcript carefully, understanding the conversational context
2. Identify likely transcription errors based on context
3. Correct obvious mistakes while preserving the speaker's intended meaning
4. Flag any corrections you make with [CORRECTED: original -> corrected]
5. Do NOT add new content or change the meaning
6. Focus especially on: names of people, places, organizations, historical events

Return the corrected transcript with inline correction notes.

TRANSCRIPT:
{transcript}
"""

NARRATIVE_EXTRACTION_PROMPT = """Analyze this transcript and extract the core narratives, themes, and key claims being made.

For each narrative/theme identified:
1. Provide a concise label (2-5 words)
2. Summarize the narrative in 1-2 sentences
3. List specific claims or assertions made
4. Note the speaker's framing/perspective
5. Identify any supporting evidence cited

Focus on substantive content, not presentation style. Extract what the speaker is actually saying about the world, events, people, systems, etc.

TRANSCRIPT:
{transcript}

Return as JSON:
{{
    "title": "Video title if apparent",
    "narratives": [
        {{
            "label": "Narrative Label",
            "summary": "Brief summary",
            "claims": ["claim 1", "claim 2"],
            "framing": "How speaker frames this",
            "evidence_cited": ["evidence 1", "evidence 2"]
        }}
    ],
    "key_entities": ["Person/Place/Org mentioned"],
    "overall_thesis": "Main argument if apparent"
}}
"""

CROSS_COMPARISON_PROMPT = """You have extracted narratives from {count} different YouTube video transcripts. Your task is to perform a deep cross-comparison analysis.

EXTRACTED NARRATIVES FROM ALL VIDEOS:
{narratives_json}

Perform the following analysis:

1. THEMATIC CLUSTERING
   - Group narratives that share common themes across videos
   - Identify which themes appear in multiple (or all) transcripts
   - Note variations in how different sources present the same theme

2. CONSISTENCY ANALYSIS
   - Find claims/narratives that are consistent across sources
   - Identify contradictions or conflicting narratives
   - Note where sources agree vs. disagree

3. NARRATIVE OVERLAP MAPPING
   - Calculate overlap scores for each major theme
   - Identify the "core consensus" narratives
   - Flag unique/outlier narratives from single sources

4. META-PATTERN DETECTION
   - What overarching worldview emerges from the combined narratives?
   - Are there shared assumptions across sources?
   - What topics/entities appear most frequently?

Return your analysis as structured JSON:
{{
    "thematic_clusters": [
        {{
            "theme": "Theme Name",
            "sources_count": N,
            "sources": ["video1", "video2"],
            "consensus_narrative": "What sources agree on",
            "variations": ["how source A differs", "how source B differs"],
            "overlap_score": 0.0-1.0
        }}
    ],
    "consensus_narratives": [
        {{
            "narrative": "Description",
            "agreement_level": "strong/moderate/weak",
            "sources": ["list"]
        }}
    ],
    "contradictions": [
        {{
            "topic": "Topic",
            "position_a": "One view",
            "position_b": "Opposing view",
            "sources_a": [],
            "sources_b": []
        }}
    ],
    "unique_narratives": [
        {{
            "narrative": "Description",
            "source": "video name",
            "significance": "Why notable"
        }}
    ],
    "meta_patterns": {{
        "shared_worldview": "Description",
        "common_assumptions": ["assumption 1", "assumption 2"],
        "most_frequent_entities": ["entity1", "entity2"],
        "emotional_framing": "Overall emotional tone"
    }}
}}
"""

SUMMARY_PROMPT = """Based on the cross-comparison analysis of {count} video transcripts, generate a dense but succinct summary.

ANALYSIS DATA:
{analysis_json}

Requirements:
1. List findings in ORDER OF THEMATIC COMMONALITY (most common themes first)
2. Be dense - maximize information per sentence
3. Be succinct - no filler, no repetition
4. Use bullet points for clarity
5. Include source attribution where relevant
6. Distinguish between consensus views and outlier perspectives

Structure:
## Core Consensus Narratives (Present in majority of sources)
- [theme]: [dense summary with key claims]

## Secondary Themes (Present in multiple sources)
- [theme]: [summary]

## Notable Unique Perspectives
- [source]: [unique angle]

## Key Entities & Actors Discussed
- [entity]: [how characterized across sources]

## Contradictions & Tensions
- [topic]: [conflicting views]

## Meta-Analysis
[2-3 sentences on overall patterns, shared assumptions, collective worldview]
"""


def check_ollama_running(ollama_host: str) -> bool:
    """Check if Ollama is running and accessible."""
    try:
        resp = _requests.get(f"{ollama_host.rstrip('/')}/api/tags", timeout=5)
        return resp.ok
    except Exception:
        return False


def ensure_ollama_running(ollama_host: str) -> bool:
    """Ensure Ollama is running, attempt to start if not."""
    import shutil
    import subprocess
    
    if check_ollama_running(ollama_host):
        return True
    
    print(f"[WARN] Ollama not responding at {ollama_host}")
    
    if shutil.which("ollama"):
        print("[INFO] Attempting to start Ollama...")
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            import time
            for _ in range(10):
                time.sleep(1)
                if check_ollama_running(ollama_host):
                    print("[INFO] Ollama started successfully")
                    return True
            print("[ERROR] Ollama started but not responding", file=sys.stderr)
        except Exception as e:
            print(f"[ERROR] Failed to start Ollama: {e}", file=sys.stderr)
    else:
        print("[ERROR] Ollama not found in PATH. Install from https://ollama.ai", file=sys.stderr)
    
    return False


class NarrativeAnalyzer:
    def __init__(
        self,
        model: str = "llama3.1:latest",
        ollama_host: str = "http://localhost:11434",
        timeout: int = 600,
        max_transcript_chars: int = 6000,
    ):
        self.model = model
        self.ollama_host = ollama_host.rstrip("/")
        self.timeout = timeout
        self.max_transcript_chars = max_transcript_chars
    
    def _call_llm(self, prompt: str, expect_json: bool = False) -> str:
        """Call Ollama API with prompt."""
        url = f"{self.ollama_host}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 2048,
            },
        }
        
        if expect_json:
            payload["format"] = "json"
        
        try:
            resp = _requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except _requests.exceptions.ConnectionError:
            raise RuntimeError(f"Cannot connect to Ollama at {self.ollama_host}. Is Ollama running?")
        except _requests.exceptions.Timeout:
            raise RuntimeError(f"Ollama request timed out after {self.timeout}s. Try a smaller model or increase --timeout.")
        except Exception as e:
            raise RuntimeError(f"Ollama API error: {e}")
    
    def interpret_transcript(self, transcript: str) -> str:
        """Correct transcription errors from accents/patois."""
        prompt = INTERPRETATION_PROMPT.format(transcript=transcript[:self.max_transcript_chars])
        return self._call_llm(prompt)
    
    def extract_narratives(self, transcript: str, filename: str) -> dict:
        """Extract narratives and themes from a transcript."""
        prompt = NARRATIVE_EXTRACTION_PROMPT.format(transcript=transcript[:self.max_transcript_chars])
        result = self._call_llm(prompt, expect_json=True)
        
        try:
            data = json.loads(result)
            data["source_file"] = filename
            return data
        except json.JSONDecodeError:
            return {"source_file": filename, "narratives": [], "error": "Failed to parse"}
    
    def cross_compare(self, all_narratives: list[dict]) -> dict:
        """Cross-compare narratives across all transcripts."""
        prompt = CROSS_COMPARISON_PROMPT.format(
            count=len(all_narratives),
            narratives_json=json.dumps(all_narratives, indent=2)[:30000]
        )
        result = self._call_llm(prompt, expect_json=True)
        
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"error": "Failed to parse cross-comparison"}
    
    def generate_summary(self, analysis: dict, count: int) -> str:
        """Generate final dense summary."""
        prompt = SUMMARY_PROMPT.format(
            count=count,
            analysis_json=json.dumps(analysis, indent=2)[:20000]
        )
        return self._call_llm(prompt)


def load_transcripts(input_dir: Path) -> list[tuple[str, str]]:
    """Load all transcript files from directory."""
    transcripts = []
    
    for f in sorted(input_dir.glob("*.txt")):
        try:
            content = f.read_text(encoding="utf-8")
            if content.strip():
                transcripts.append((f.name, content))
        except Exception as e:
            print(f"  [WARN] Could not read {f.name}: {e}", file=sys.stderr)
    
    return transcripts


def process_single_transcript(
    args_tuple: tuple,
) -> tuple[str, str, dict]:
    """
    Process a single transcript: interpret and extract narratives.
    Returns (filename, interpreted_content, narratives_dict)
    
    Designed to run in parallel via ThreadPoolExecutor.
    """
    filename, content, analyzer, skip_interpretation = args_tuple
    
    interpreted = content
    if not skip_interpretation:
        try:
            interpreted = analyzer.interpret_transcript(content)
        except Exception as e:
            print(f"  [WARN] [{filename}] Interpretation failed: {e}")
    
    narratives = {"source_file": filename, "narratives": [], "error": None}
    try:
        narratives = analyzer.extract_narratives(interpreted, filename)
        n_count = len(narratives.get("narratives", []))
        print(f"  [OK] [{filename}] Extracted {n_count} narratives")
    except Exception as e:
        print(f"  [WARN] [{filename}] Extraction failed: {e}")
        narratives["error"] = str(e)
    
    return (filename, interpreted, narratives)


def run_analysis_without_llm(transcripts: list[tuple[str, str]], output_path: Path) -> None:
    """Generate a template analysis file when no LLM API is available."""
    print("\n[INFO] No LLM API available. Generating analysis template...")
    
    content = f"""# Narrative Analysis Template
Generated: {_dt.datetime.now().isoformat()}
Transcripts analyzed: {len(transcripts)}

## Input Files
"""
    
    for filename, text in transcripts:
        word_count = len(text.split())
        content += f"- **{filename}**: {word_count:,} words\n"
    
    content += """
---

## STEP 1: Transcript Interpretation (Manual Required)

For each transcript, review and correct:
- [ ] Proper names (people, places, organizations)
- [ ] Technical terms and jargon
- [ ] Accent/dialect transcription errors
- [ ] Contextual misinterpretations

---

## STEP 2: Narrative Extraction (Per Transcript)

For each transcript, identify:
1. Core thesis/argument
2. Key claims made
3. Evidence or sources cited
4. Framing and perspective
5. Key entities discussed

---

## STEP 3: Cross-Comparison

### Common Themes Across Sources
| Theme | Sources | Consensus View |
|-------|---------|----------------|
| [Theme 1] | [Which videos] | [Shared perspective] |

### Contradictions
| Topic | Position A (Sources) | Position B (Sources) |
|-------|---------------------|---------------------|

### Unique Perspectives
| Source | Unique Angle |
|--------|--------------|

---

## STEP 4: Summary (By Thematic Commonality)

### Core Consensus Narratives
1. 

### Secondary Themes
1. 

### Key Entities
- 

### Meta-Analysis
[Overall patterns and shared assumptions]

---

## Raw Transcript Excerpts

"""
    
    for filename, text in transcripts[:5]:
        excerpt = text[:2000] + "..." if len(text) > 2000 else text
        content += f"### {filename}\n```\n{excerpt}\n```\n\n"
    
    output_path.write_text(content, encoding="utf-8")
    print(f"  -> Template saved to: {output_path}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze and cross-compare narratives from YouTube transcripts"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing transcript .txt files",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory for analysis (default: current directory)",
    )
    parser.add_argument(
        "--model",
        default="llama3.1:8b",
        help="Ollama model to use (default: llama3.1:8b)",
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama API host (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--skip-interpretation",
        action="store_true",
        help="Skip transcript interpretation/correction step",
    )
    parser.add_argument(
        "--json-output",
        help="Also save raw analysis as JSON to this path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel workers for transcript processing (default: 2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Process transcripts in batches of this size (0 = all at once)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout in seconds for each Ollama request (default: 600)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=6000,
        help="Max transcript characters to send to LLM (default: 6000)",
    )
    
    args = parser.parse_args(argv)
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}", file=sys.stderr)
        return 1
    
    run_timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"narrative_analysis_{run_timestamp}.md"
    
    print(f"[START] Narrative Analyzer - Run: {run_timestamp}")
    print(f"  Input: {input_dir}")
    print(f"  Output: {output_path}")
    
    transcripts = load_transcripts(input_dir)
    print(f"  Found {len(transcripts)} transcript files")
    
    if not transcripts:
        print("[ERROR] No transcripts found to analyze.", file=sys.stderr)
        return 1
    
    print(f"  Model: {args.model}")
    print(f"  Ollama: {args.ollama_host}")
    print(f"  Timeout: {args.timeout}s, Max chars: {args.max_chars}")
    
    if not ensure_ollama_running(args.ollama_host):
        print("[ERROR] Cannot proceed without Ollama. Exiting.", file=sys.stderr)
        return 1
    
    analyzer = NarrativeAnalyzer(
        model=args.model,
        ollama_host=args.ollama_host,
        timeout=args.timeout,
        max_transcript_chars=args.max_chars,
    )
    
    interpreted_transcripts = []
    all_narratives = []
    
    work_items = [
        (filename, content, analyzer, args.skip_interpretation)
        for filename, content in transcripts
    ]
    
    batch_size = args.batch_size if args.batch_size > 0 else len(work_items)
    num_batches = (len(work_items) + batch_size - 1) // batch_size
    
    print(f"  Workers: {args.workers}, Batch size: {batch_size}, Batches: {num_batches}")
    print(f"\n[PARALLEL PROCESSING] Processing {len(transcripts)} transcripts...")
    
    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(work_items))
        batch = work_items[batch_start:batch_end]
        
        if num_batches > 1:
            print(f"\n[BATCH {batch_idx + 1}/{num_batches}] Processing {len(batch)} transcripts...")
        
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_single_transcript, item): item[0]
                for item in batch
            }
            
            for future in as_completed(futures):
                filename = futures[future]
                try:
                    fname, interpreted, narratives = future.result()
                    interpreted_transcripts.append((fname, interpreted))
                    all_narratives.append(narratives)
                except Exception as e:
                    print(f"  [ERROR] [{filename}] Processing failed: {e}")
                    all_narratives.append({"source_file": filename, "narratives": [], "error": str(e)})
    
    print(f"\n[CROSS-COMPARISON] Analyzing {len(all_narratives)} transcript narratives...")
    try:
        comparison = analyzer.cross_compare(all_narratives)
    except Exception as e:
        print(f"  [WARN] Cross-comparison failed: {e}")
        comparison = {"error": str(e)}
    
    print("\n[SUMMARY] Generating final summary...")
    try:
        summary = analyzer.generate_summary(comparison, len(transcripts))
    except Exception as e:
        print(f"  [WARN] Summary generation failed: {e}")
        summary = f"Summary generation failed: {e}"
    
    output_content = f"""# Narrative Analysis Report
Generated: {_dt.datetime.now().isoformat()}
Transcripts Analyzed: {len(transcripts)}
Model: {args.model} (Ollama)

## Input Files
"""
    
    for filename, _ in transcripts:
        output_content += f"- {filename}\n"
    
    output_content += f"""
---

{summary}

---

## Detailed Cross-Comparison Data

```json
{json.dumps(comparison, indent=2)}
```

---

## Per-Transcript Narratives

"""
    
    for narr in all_narratives:
        output_content += f"### {narr.get('source_file', 'Unknown')}\n"
        output_content += f"**Overall Thesis:** {narr.get('overall_thesis', 'N/A')}\n\n"
        
        for n in narr.get("narratives", []):
            output_content += f"- **{n.get('label', 'Unlabeled')}**: {n.get('summary', '')}\n"
        
        output_content += "\n"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_content, encoding="utf-8")
    print(f"\n[OUTPUT] Analysis saved to: {output_path}")
    
    if args.json_output:
        json_path = Path(args.json_output)
        json_data = {
            "run_timestamp": run_timestamp,
            "transcripts": [f for f, _ in transcripts],
            "narratives": all_narratives,
            "comparison": comparison,
        }
        json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")
        print(f"[OUTPUT] JSON data saved to: {json_path}")
    
    print("[END]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
