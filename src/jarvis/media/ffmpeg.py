"""
ffmpeg.py
=========
Thin, dependency-free wrapper around the system ffmpeg/ffprobe binaries.

Every function degrades with a clear error when ffmpeg is not installed, so
the assistant never crashes on a machine without it.
"""

import os
import shutil
import subprocess
import tempfile

FFMPEG = shutil.which('ffmpeg')
FFPROBE = shutil.which('ffprobe')


def has_ffmpeg() -> bool:
    return FFMPEG is not None


def _require_ffmpeg() -> str:
    if not FFMPEG:
        raise RuntimeError('ffmpeg not found. Install ffmpeg and add it to PATH.')
    return FFMPEG


def _run(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_require_ffmpeg(), *args], capture_output=True, text=True, timeout=timeout
    )


def get_duration(src: str) -> float:
    """Return duration in seconds via ffprobe (0.0 if unavailable)."""
    if not FFPROBE or not os.path.exists(src):
        return 0.0
    try:
        res = subprocess.run(
            [
                FFPROBE,
                '-v',
                'error',
                '-show_entries',
                'format=duration',
                '-of',
                'default=noprint_wrappers=1:nokey=1',
                src,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return float(res.stdout.strip())
    except Exception:
        return 0.0


def cut(src: str, dst: str, start: float, end: float) -> str:
    """Frame-accurate cut (re-encodes)."""
    _run(
        ['-y', '-i', src, '-ss', str(start), '-to', str(end), '-c:v', 'libx264', '-c:a', 'aac', dst]
    )
    return dst


def trim(src: str, dst: str, duration: float) -> str:
    """Trim to `duration` seconds."""
    _run(['-y', '-i', src, '-t', str(duration), '-c:v', 'libx264', '-c:a', 'aac', dst])
    return dst


def concat(paths: list[str], dst: str) -> str:
    """Concatenate clips (stream copy)."""
    list_file = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8')
    try:
        for path in paths:
            list_file.write(f"file '{os.path.abspath(path)}'\n")
        list_file.close()
        _run(['-y', '-f', 'concat', '-safe', '0', '-i', list_file.name, '-c', 'copy', dst])
    finally:
        try:
            os.remove(list_file.name)
        except OSError:
            pass
    return dst


def reframe_9x16(src: str, dst: str, width: int = 1080, height: int = 1920) -> str:
    """Fit the video inside a 9:16 frame with black padding."""
    _run(
        [
            '-y',
            '-i',
            src,
            '-vf',
            f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
            f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black',
            '-c:v',
            'libx264',
            '-c:a',
            'aac',
            dst,
        ]
    )
    return dst


def overlay(src: str, overlay_src: str, dst: str, x: int = 0, y: int = 0) -> str:
    """Overlay one video/image on top of another."""
    _run(
        [
            '-y',
            '-i',
            src,
            '-i',
            overlay_src,
            '-filter_complex',
            f'[0:v][1:v]overlay={x}:{y}',
            '-c:a',
            'copy',
            dst,
        ]
    )
    return dst
