
from datetime import datetime, timezone


class ConversationMemory:
    """Stores and manages conversation history across sessions."""

    VALID_ROLES = {"user", "assistant", "system"}

    def __init__(self, max_messages=50):
        if (
            not isinstance(max_messages, int)
            or isinstance(max_messages, bool)
            or max_messages <= 0
        ):
            raise ValueError("max_messages must be a positive integer")

        self.max_messages = max_messages
        self.sessions = {}

    def _validate_session_id(self, session_id):
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string")

        if not session_id.strip():
            raise ValueError("session_id cannot be empty")

    def _validate_role(self, role):
        if not isinstance(role, str):
            raise TypeError("role must be a string")

        if role not in self.VALID_ROLES:
            raise ValueError(
                "role must be user, assistant, or system"
            )

    def _validate_content(self, content):
        if not isinstance(content, str):
            raise TypeError("content must be a string")

        if not content.strip():
            raise ValueError("content cannot be empty")

    def add_message(self, session_id, role, content):
        """Add a message to a conversation session."""
        self._validate_session_id(session_id)
        self._validate_role(role)
        self._validate_content(content)

        if session_id not in self.sessions:
            self.sessions[session_id] = []

        message = {
            "role": role,
            "content": content.strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        self.sessions[session_id].append(message)

        # Keep only the most recent messages.
        if len(self.sessions[session_id]) > self.max_messages:
            self.sessions[session_id] = (
                self.sessions[session_id][-self.max_messages:]
            )

        return message.copy()

    def add_exchange(self, session_id, user_message, assistant_message):
        """Add a user message and assistant response."""
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", assistant_message)

        return self.get_history(session_id)

    def get_history(self, session_id):
        """Return the complete history of a session."""
        self._validate_session_id(session_id)

        return [
            message.copy()
            for message in self.sessions.get(session_id, [])
        ]

    def get_recent_history(self, session_id, limit=5):
        """Return the most recent messages."""
        self._validate_session_id(session_id)

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            raise ValueError("limit must be a positive integer")

        history = self.sessions.get(session_id, [])

        return [
            message.copy()
            for message in history[-limit:]
        ]

    def get_message_count(self, session_id):
        """Return the number of messages in a session."""
        self._validate_session_id(session_id)

        return len(self.sessions.get(session_id, []))

    def get_all_session_ids(self):
        """Return all existing session IDs."""
        return list(self.sessions.keys())

    def format_history(self, session_id, limit=None):
        """Format conversation history into readable prompt text."""
        self._validate_session_id(session_id)

        if limit is None:
            history = self.get_history(session_id)
        else:
            history = self.get_recent_history(session_id, limit)

        formatted = []

        for message in history:
            role = message["role"].capitalize()
            formatted.append(
                f"{role}: {message['content']}"
            )

        return "\n".join(formatted)

    def clear_session(self, session_id):
        """Clear a particular conversation session."""
        self._validate_session_id(session_id)

        if session_id in self.sessions:
            del self.sessions[session_id]
            return True

        return False

    def clear_all_sessions(self):
        """Clear every conversation session."""
        count = len(self.sessions)
        self.sessions.clear()
        return count
