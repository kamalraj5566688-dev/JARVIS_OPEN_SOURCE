"""
clip.py
=======
Turn a long video into short 9:16 clips.

Uses PySceneDetect when available; otherwise falls back to fixed-length chunks
so the feature works without extra dependencies.
"""

import os

from jarvis.media.ffmpeg import cut, get_duration, has_ffmpeg, reframe_9x16

FALLBACK_CHUNK = 30.0


def detect_scenes(src: str, threshold: float = 30.0) -> list[tuple[float, float]]:
    """Return (start, end) scene pairs; falls back to fixed chunks."""
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(src, ContentDetector(threshold=threshold))
        pairs = [(s[0].get_seconds(), s[1].get_seconds()) for s in scenes]
        if pairs:
            return pairs
    except Exception:
        pass

    duration = get_duration(src)
    if duration <= 0:
        return []
    return [
        (i, min(i + FALLBACK_CHUNK, duration)) for i in range(0, int(duration), int(FALLBACK_CHUNK))
    ]


def make_clips(
    src: str,
    out_dir: str,
    max_clips: int = 10,
    width: int = 1080,
    height: int = 1920,
) -> list[str]:
    """Cut `src` into 9:16 clips and return their paths."""
    if not has_ffmpeg():
        raise RuntimeError('ffmpeg not found. Install ffmpeg and add it to PATH.')
    if not os.path.exists(src):
        raise FileNotFoundError(src)

    os.makedirs(out_dir, exist_ok=True)
    scenes = detect_scenes(src)
    clips: list[str] = []
    for i, (start, end) in enumerate(scenes[:max_clips]):
        raw = os.path.join(out_dir, f'clip_{i + 1:02d}.mp4')
        cut(src, raw, start, end)
        out = os.path.join(out_dir, f'clip_{i + 1:02d}_9x16.mp4')
        reframe_9x16(raw, out, width=width, height=height)
        clips.append(out)
    return clips
