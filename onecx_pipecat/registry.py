"""In-process registry of live voice sessions, so a dropped client can resume.

A session stays registered while it is ready or waiting, detached, for a
``resume_session`` within its grace period; it removes itself once closed.
The registry is process-local: a resume must reach the replica that holds
the session (one replica, or sticky routing by connection).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onecx_pipecat.session import VoiceSession


class SessionRegistry:
    def __init__(self, check_interval: float = 5.0) -> None:
        # How often each session's watcher checks token expiry, the maximum
        # duration and, while detached, the resume grace period.
        self.check_interval = check_interval
        self._sessions: dict[str, VoiceSession] = {}

    def add(self, session: VoiceSession) -> None:
        self._sessions[session.session_id] = session

    def get(self, session_id: str) -> VoiceSession | None:
        return self._sessions.get(session_id)

    def remove(self, session: VoiceSession) -> None:
        if self._sessions.get(session.session_id) is session:
            del self._sessions[session.session_id]

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._sessions
