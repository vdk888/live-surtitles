#!/usr/bin/env python3
"""
Prepare a plain-text script for the Live Surtitles system.

Reads a source-language script file, segments it into subtitle-sized chunks,
and optionally generates literary-quality translations via the Claude API.

Usage:
    python prepare_script.py --input script_fr.txt --output script.json
    python prepare_script.py --input script_fr.txt --output script.json --no-translate

Input format:
    Plain text file.  Paragraphs (separated by blank lines) become subtitle
    candidates.  Stage directions in parentheses are stripped.  Music cues
    like [1. Scene title] are stripped.

Output format:
    JSON file with fields:
        title     — production title (set with --title)
        segments  — list of {id, fr, en} objects

Translation:
    Requires ANTHROPIC_API_KEY environment variable.  Each segment is sent to
    Claude in batches of 20.  Use --no-translate to skip and fill in the "en"
    field later.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path


def clean_text(text: str) -> str:
    """Remove stage directions (italic text in parentheses) and formatting."""
    # Remove stage directions: (italic text in parens)
    text = re.sub(r'\(Il [^)]+\)', '', text)
    text = re.sub(r'\(Noir[^)]*\)', '', text)
    text = re.sub(r'\(Temps[^)]*\)', '', text)
    text = re.sub(r'\(On [^)]+\)', '', text)
    text = re.sub(r'\(Dans [^)]+\)', '', text)
    # Remove music/scene cues like [1. Scene title]
    text = re.sub(r'\[\d+\.\s*[^\]]+\]', '', text)
    # Clean up whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'  +', ' ', text)
    return text.strip()


def segment_text(text: str, max_chars: int = 200, min_chars: int = 30) -> list[dict]:
    """
    Split text into subtitle-sized segments.
    Each segment is 1-3 sentences, roughly 5-10 seconds of speech.
    """
    # Split into paragraphs
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

    segments = []
    seg_id = 1

    for para in paragraphs:
        # Skip very short lines (likely stage directions that slipped through)
        if len(para) < min_chars and not para.startswith('-'):
            # Still include dialogue markers
            if para.startswith('-') or len(para) > 10:
                segments.append({"id": seg_id, "fr": para, "en": ""})
                seg_id += 1
            continue

        # Split paragraph into sentences
        sentences = re.split(r'(?<=[.!?])\s+', para)

        current = ""
        for sent in sentences:
            if len(current) + len(sent) + 1 > max_chars and current:
                segments.append({"id": seg_id, "fr": current.strip(), "en": ""})
                seg_id += 1
                current = sent
            else:
                current = (current + " " + sent).strip() if current else sent

        if current.strip():
            segments.append({"id": seg_id, "fr": current.strip(), "en": ""})
            seg_id += 1

    return segments


def translate_with_claude(segments: list[dict], api_key: str, source_lang: str = "French") -> list[dict]:
    """Translate segments using Claude API for literary quality."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    system_prompt = f"""You are translating a theatrical script from {source_lang} for live English surtitles.

Rules:
- Maintain literary quality — poetic but clear
- Keep sentences concise — these will be displayed as surtitles on a screen
- Dialogue lines (starting with -) should feel natural as spoken English
- Preserve proper nouns, place names, and titles exactly
- Translate the emotion and rhythm, not just the words"""

    batch_size = 20
    for i in range(0, len(segments), batch_size):
        batch = segments[i:i + batch_size]
        source_texts = "\n---\n".join(f"[{s['id']}] {s['fr']}" for s in batch)

        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            system=system_prompt,
            messages=[{
                "role": "user",
                "content": f"""Translate each numbered segment to English. Return ONLY the translations in the exact same format:

{source_texts}

Return each translation as:
[ID] English translation

No explanations, no notes — just the numbered translations."""
            }]
        )

        # Parse response
        response_text = response.content[0].text
        for line in response_text.strip().split('\n'):
            match = re.match(r'\[(\d+)\]\s*(.+)', line.strip())
            if match:
                seg_id = int(match.group(1))
                translation = match.group(2).strip()
                # Find matching segment
                for s in segments:
                    if s['id'] == seg_id:
                        s['en'] = translation
                        break

        print(f"  Translated {min(i + batch_size, len(segments))}/{len(segments)} segments")
        time.sleep(1)  # Rate limiting

    return segments


def main():
    parser = argparse.ArgumentParser(description="Prepare surtitle script from plain text")
    parser.add_argument("--input", required=True, help="Input source-language text file")
    parser.add_argument("--output", default="script.json", help="Output JSON file")
    parser.add_argument("--title", default="My Production", help="Production title written into script.json")
    parser.add_argument("--no-translate", action="store_true", help="Skip translation (output source only)")
    parser.add_argument("--max-chars", type=int, default=200, help="Max chars per segment")
    args = parser.parse_args()

    # Read input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found")
        sys.exit(1)

    text = input_path.read_text(encoding="utf-8")
    print(f"Read {len(text)} chars from {input_path}")

    # Clean and segment
    cleaned = clean_text(text)
    segments = segment_text(cleaned, max_chars=args.max_chars)
    print(f"Created {len(segments)} segments")

    # Translate
    if not args.no_translate:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            # Try reading from common locations
            for path in ["~/.anthropic/api_key", "~/.config/anthropic/api_key"]:
                p = Path(path).expanduser()
                if p.exists():
                    api_key = p.read_text().strip()
                    break

        if api_key:
            print("Translating with Claude...")
            segments = translate_with_claude(segments, api_key)
            # Check for untranslated
            untranslated = sum(1 for s in segments if not s['en'])
            if untranslated:
                print(f"Warning: {untranslated} segments still untranslated")
        else:
            print("Warning: No ANTHROPIC_API_KEY found — skipping translation")
            print("Set ANTHROPIC_API_KEY env var or run with --no-translate")

    # Output
    output = {
        "title": args.title,
        "segments": segments,
    }

    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(segments)} segments to {output_path}")

    # Print sample
    print("\n--- Sample segments ---")
    for s in segments[:5]:
        print(f"  [{s['id']}] FR: {s['fr'][:60]}...")
        if s['en']:
            print(f"       EN: {s['en'][:60]}...")


if __name__ == "__main__":
    main()
