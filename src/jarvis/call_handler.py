"""
call_handler.py
===============
Desktop call detection and handling for J.A.R.V.I.S.

Phase 1 is fully local: it detects known call windows (Zoom, Teams, Skype,
Phone, Webex, RingCentral, Dialpad), decides whether to ask the owner or
auto-answer based on presence, and can focus/answer/decline the call window.

No telephony account is required. Answering uses a configurable hotkey
(JARVIS_CALL_ANSWER_HOTKEY) or simply focuses the window for a manual click.
"""

import os
from dataclasses import dataclass

CALL_WINDOW_KEYWORDS = (
    'zoom',
    'microsoft teams',
    'teams',
    'skype',
    'phone',
    'dialpad',
    'ringcentral',
    'webex',
)


def detect_incoming_call() -> str | None:
    """Return the title of a known call window, or None."""
    try:
        import pygetwindow as gw

        for win in gw.getAllWindows():
            title = (win.title or '').lower()
            if any(keyword in title for keyword in CALL_WINDOW_KEYWORDS):
                return win.title
    except Exception:
        pass
    return None


def is_user_present(idle_seconds: float = 120.0) -> bool:
    """True if the user used the keyboard/mouse within `idle_seconds`."""
    try:
        import ctypes

        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [('cbSize', ctypes.c_uint), ('dwTime', ctypes.c_uint)]

        info = LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(info)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            idle_ms = ctypes.windll.kernel32.GetTickCount() - info.dwTime
            return idle_ms < idle_seconds * 1000
    except Exception:
        pass
    return True


def focus_call_window(title: str) -> bool:
    """Bring the call window to the foreground."""
    if not title:
        return False
    try:
        import pygetwindow as gw

        for win in gw.getAllWindows():
            if win.title == title:
                if win.isMinimized:
                    win.restore()
                win.activate()
                return True
    except Exception:
        pass
    return False


def answer_call(title: str = '') -> str:
    """Answer the active call (focus + optional hotkey)."""
    if title:
        focus_call_window(title)
    hotkey = os.environ.get('JARVIS_CALL_ANSWER_HOTKEY', '').strip()
    if hotkey:
        try:
            import pyautogui

            pyautogui.hotkey(*[part.strip() for part in hotkey.split('+')])
            return 'Call answered, sir.'
        except Exception as exc:
            return f'Could not press the answer hotkey: {exc}'
    return 'Call window focused. Please click Answer, sir.'


def decline_call(title: str = '') -> str:
    """Decline the active call (focus + optional hotkey)."""
    if title:
        focus_call_window(title)
    hotkey = os.environ.get('JARVIS_CALL_DECLINE_HOTKEY', '').strip()
    if hotkey:
        try:
            import pyautogui

            pyautogui.hotkey(*[part.strip() for part in hotkey.split('+')])
            return 'Call declined, sir.'
        except Exception as exc:
            return f'Could not press the decline hotkey: {exc}'
    return 'Call window focused. Please click Decline, sir.'


@dataclass
class CallDecision:
    action: str  # 'ask' | 'auto_answer' | 'ignore'
    window: str


class CallPolicy:
    """Decides what to do when a call window appears."""

    def __init__(self, auto_answer: bool = False, ask: bool = True, idle_seconds: float = 120.0):
        self.auto_answer = auto_answer
        self.ask = ask
        self.idle_seconds = idle_seconds
        self._last_window: str | None = None

    def evaluate(self, window: str | None) -> CallDecision:
        if not window:
            self._last_window = None
            return CallDecision('ignore', '')

        # Only react once per distinct call window.
        if window == self._last_window:
            return CallDecision('ignore', window)
        self._last_window = window

        if is_user_present(self.idle_seconds):
            return CallDecision('ask' if self.ask else 'ignore', window)
        return CallDecision('auto_answer' if self.auto_answer else 'ignore', window)
