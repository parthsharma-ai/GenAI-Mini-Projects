
from datetime import datetime, timezone
from uuid import uuid4


class SessionManager:
    """Creates and manages independent chatbot sessions."""

    def __init__(self, conversation_memory=None):
        self.conversation_memory = conversation_memory
        self.sessions = {}

        if conversation_memory is not None:
            if not callable(
                getattr(conversation_memory, "clear_session", None)
            ):
                raise TypeError(
                    "conversation_memory must provide clear_session()"
                )

    def _validate_session_id(self, session_id):
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string")

        if not session_id.strip():
            raise ValueError("session_id cannot be empty")

    def _validate_title(self, title):
        if title is not None and not isinstance(title, str):
            raise TypeError("title must be a string or None")

        if title is not None and not title.strip():
            raise ValueError("title cannot be empty")

    def _timestamp(self):
        return datetime.now(timezone.utc).isoformat()

    def create_session(self, title="New Chat", session_id=None):
        """Create a new session and return its metadata."""

        self._validate_title(title)

        if session_id is None:
            session_id = str(uuid4())
        else:
            self._validate_session_id(session_id)

        if session_id in self.sessions:
            raise ValueError("Session ID already exists")

        now = self._timestamp()

        session = {
            "session_id": session_id,
            "title": title.strip(),
            "created_at": now,
            "updated_at": now,
        }

        self.sessions[session_id] = session

        return session.copy()

    def get_session(self, session_id):
        """Retrieve a session by its ID."""

        self._validate_session_id(session_id)

        session = self.sessions.get(session_id)

        return session.copy() if session else None

    def list_sessions(self):
        """Return all sessions ordered by latest activity."""

        sessions = [
            session.copy()
            for session in self.sessions.values()
        ]

        return sorted(
            sessions,
            key=lambda session: session["updated_at"],
            reverse=True,
        )

    def session_exists(self, session_id):
        """Check whether a session exists."""

        self._validate_session_id(session_id)

        return session_id in self.sessions

    def get_session_count(self):
        """Return the total number of sessions."""

        return len(self.sessions)

    def update_activity(self, session_id):
        """Update the last activity timestamp."""

        self._validate_session_id(session_id)

        if session_id not in self.sessions:
            return False

        self.sessions[session_id]["updated_at"] = self._timestamp()

        return True

    def rename_session(self, session_id, new_title):
        """Rename an existing session."""

        self._validate_session_id(session_id)
        self._validate_title(new_title)

        if new_title is None:
            raise ValueError("new_title cannot be None")

        if session_id not in self.sessions:
            return False

        self.sessions[session_id]["title"] = new_title.strip()
        self.update_activity(session_id)

        return True

    def delete_session(self, session_id):
        """Delete a session and its conversation history."""

        self._validate_session_id(session_id)

        if session_id not in self.sessions:
            return False

        if self.conversation_memory is not None:
            self.conversation_memory.clear_session(session_id)

        del self.sessions[session_id]

        return True

    def clear_all_sessions(self):
        """Delete all sessions and their conversation histories."""

        session_ids = list(self.sessions.keys())

        for session_id in session_ids:
            if self.conversation_memory is not None:
                self.conversation_memory.clear_session(session_id)

        count = len(session_ids)
        self.sessions.clear()

        return count

