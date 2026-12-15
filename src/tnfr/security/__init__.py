"""Path admission and cache-signature helpers used by the engine.

``paths`` validates file paths for the JSON readers and writers and for the
persistent cache layers. ``crypto`` builds the HMAC signer and validator of the
signed cache envelope. Neither authenticates content semantics or replaces
access control.
"""

from __future__ import annotations

from .paths import PathTraversalError, resolve_safe_path, validate_file_path

__all__ = (
    "PathTraversalError",
    "validate_file_path",
    "resolve_safe_path",
)
