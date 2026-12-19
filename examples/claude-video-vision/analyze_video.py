#!/usr/bin/env python3
"""Analyze a video with Claude by sampling frames.

Claude's Messages API accepts image content blocks, not video files directly.
This example extracts representative frames and sends them as JPEG images.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


DEFAULT_MODEL = "claude-sonnet-4-20250514"
DEFAULT_PROMPT = "Describe what happens in this video. Include key actions, people, objects, and timestamps."


def extract_frames(video_path: Path, frame_count: int) -> list[tuple[float, str]]:
    if cv2 is None:
        raise RuntimeError("Install the video dependencies with: pip install -r requirements.txt")
    if frame_count < 1:
        raise ValueError("frame-count must be at least 1")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    indices = sorted(
        set(
            round(index * (frame_total - 1) / max(frame_count - 1, 1))
            for index in range(frame_count)
        )
    )

    frames: list[tuple[float, str]] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue

        height, width = frame.shape[:2]
        max_dimension = 1568
        scale = min(1.0, max_dimension / max(height, width))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue

        timestamp = index / fps if fps > 0 else 0
        jpeg = base64.b64encode(encoded.tobytes()).decode("ascii")
        frames.append((timestamp, jpeg))

    capture.release()
    if not frames:
        raise RuntimeError("No frames could be extracted")
    return frames


def analyze_video(
    video_path: Path,
    prompt: str,
    model: str,
    frame_count: int,
    api_key: str | None = None,
) -> str:
    if Anthropic is None:
        raise RuntimeError("Install the SDK with: pip install -r requirements.txt")

    frames = extract_frames(video_path, frame_count)
    content: list[dict[str, object]] = [
        {
            "type": "text",
            "text": f"{prompt}\n\nFrames are sampled from the video and labeled below.",
        }
    ]
    for timestamp, jpeg in frames:
        content.extend(
            [
                {
                    "type": "text",
                    "text": f"Frame at approximately {timestamp:.1f} seconds:",
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": jpeg,
                    },
                },
            ]
        )

    client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=model,
        max_tokens=1200,
        messages=[{"role": "user", "content": content}],
    )
    return "".join(block.text for block in response.content if hasattr(block, "text"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a video with Claude")
    parser.add_argument("video", type=Path, help="Path to an MP4, MOV, AVI, or WebM video")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", default=os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--frames", type=int, default=8, dest="frame_count")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = analyze_video(
            args.video,
            args.prompt,
            args.model,
            args.frame_count,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
