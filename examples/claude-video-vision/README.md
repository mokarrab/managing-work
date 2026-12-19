# Claude video vision example

Claude's Messages API does not accept raw video files in a standard image content block.
This example converts a local video into timestamped JPEG frames, then sends those frames
to Claude for visual analysis. This works across supported Claude text and vision models
without a provider-specific video pipeline.

## Direct provider video mode

When a Claude deployment exposes a provider-specific video or URI input (for example,
through a platform adapter), use that provider's native video content block instead of
base64 JPEG frames. Keep the content contract as:

- a video or video URI
- an analysis prompt
- a sampling or frame-rate limit
- the model name

Do not assume that an SDK accepts a raw video path; provider APIs differ. The portable
implementation in `analyze_video.py` is frame-based and works with Anthropic's Messages API.

## Setup

```bash
python -m pip install -r requirements.txt
export ANTHROPIC_API_KEY="..."
python analyze_video.py path/to/video.mp4
```

On Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:ANTHROPIC_API_KEY="..."
python analyze_video.py C:\path\to\video.mp4
```

## Options

```bash
python analyze_video.py video.mp4 \
  --prompt "Identify defects and summarize each step with timestamps." \
  --frames 12 \
  --model claude-sonnet-4-20250514
```

Increase `--frames` for more temporal detail. Fewer frames are cheaper and faster.
The script resizes frames to fit Claude's image limits and labels each frame with an
approximate timestamp.
