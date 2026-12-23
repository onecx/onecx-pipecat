"""Resolve ``credentialRef`` values from the agent configuration to secrets.

Provider references resolve to mounted files; other references use the
operator-provisioned ``ONECX_CREDENTIALS__REFS`` map.
"""

from __future__ import annotations

import re
from pathlib import Path

from onecx_pipecat.config import CredentialsSettings


class CredentialError(Exception):
    """Raised when a credential reference cannot be resolved (fail closed)."""


class CredentialResolver:
    def __init__(self, settings: CredentialsSettings | None = None) -> None:
        settings = settings or CredentialsSettings()
        self._refs = settings.refs
        self._directory = Path(settings.directory)

    def resolve(self, ref: str) -> str:
        """Return the secret for ``ref``; errors never include the secret."""
        if not ref or not ref.strip():
            raise CredentialError("credential reference is empty")
        if ref.startswith("credential://provider/"):
            match = re.fullmatch(r"credential://provider/([A-Za-z0-9_-]+)/api-key", ref)
            if match is None:
                raise CredentialError("invalid provider credential reference")
            try:
                value = (self._directory / match.group(1) / "api-key").read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                raise CredentialError("provider credential is unavailable") from None
            if not value.strip():
                raise CredentialError("provider credential is blank")
            return value
        secret = self._refs.get(ref)
        if secret is None:
            raise CredentialError(f"unknown credential reference: {ref!r}")
        value = secret.get_secret_value()
        if not value.strip():
            raise CredentialError(f"credential for reference {ref!r} is blank")
        return value
