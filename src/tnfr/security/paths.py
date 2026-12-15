"""File-path admission for engine readers and writers.

``validate_file_path`` rejects traversal components, null bytes, home
expansion, line breaks and, unless allowed, absolute paths and unlisted
extensions. ``resolve_safe_path`` additionally requires the resolved target to
stay inside a base directory. These are syntactic and containment checks on a
path: they do not authenticate a file's content, apply access control or make
a later open atomic with the check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..errors import TNFRValueError

__all__ = [
    "PathTraversalError",
    "validate_file_path",
    "resolve_safe_path",
]


class PathTraversalError(TNFRValueError):
    """Raised when path traversal attempt is detected."""


def validate_file_path(
    path: str | Path,
    *,
    allow_absolute: bool = False,
    allowed_extensions: Sequence[str] | None = None,
) -> Path:
    """Validate a file path before a reader or writer uses it.

    Parameters
    ----------
    path : str | Path
        The file path to validate.
    allow_absolute : bool, default=False
        Whether to allow absolute paths. Default is False for user input.
    allowed_extensions : Sequence[str] | None, default=None
        list of allowed file extensions (e.g., ['.json', '.yaml', '.toml']).
        If None, any extension is allowed.

    Returns
    -------
    Path
        The validated path as a Path object.

    Raises
    ------
    PathTraversalError
        If path traversal patterns are detected.
    TNFRValueError
        If the path is invalid or contains unsafe patterns.

    Examples
    --------
    >>> validate_file_path("config.json", allowed_extensions=['.json', '.yaml'])
    PosixPath('config.json')

    >>> validate_file_path("data/export.csv")
    PosixPath('data/export.csv')

    >>> validate_file_path("../../../etc/passwd")  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    PathTraversalError: Path traversal detected
    """
    if not path:
        raise TNFRValueError(
            "Path cannot be empty",
            context={"path": path},
            suggestion="Provide a valid file path.",
        )

    # Convert to Path object
    path_obj = Path(path)
    path_str = str(path)
    path_parts = Path(path).parts

    # Check for null bytes (common in exploit attempts) - do this before resolve()
    if "\x00" in path_str:
        raise TNFRValueError(
            f"Null byte detected in path: {path!r}",
            context={"path": path_str},
            suggestion="Remove null bytes from the path.",
        )

    # Check for path traversal attempts in the original path first
    if ".." in path_parts:
        raise PathTraversalError(
            f"Path traversal detected in {path!r}",
            context={"path": path_str},
            suggestion="Relative parent directory references (..) are not allowed.",
        )

    # Normalize the path to resolve any . or .. components
    try:
        # Use resolve() with strict=False to normalize without checking existence
        normalized = path_obj.resolve()
    except (OSError, RuntimeError, ValueError) as e:
        # Catch embedded null byte errors from resolve()
        error_msg = str(e)
        if "null byte" in error_msg.lower():
            raise TNFRValueError(
                f"Null byte detected in path: {path!r}",
                context={"path": path_str, "error": error_msg},
                suggestion="Remove null bytes from the path.",
            ) from e
        raise TNFRValueError(
            f"Invalid path: {path}",
            context={"path": path_str, "error": error_msg},
            suggestion="Check path syntax and permissions.",
        ) from e

    # Check for absolute paths if not allowed
    if not allow_absolute and normalized.is_absolute():
        # For relative paths, ensure they don't escape to absolute paths
        if not Path(path).is_absolute():
            # This is a relative path that was resolved to absolute
            # We need to check if it contains .. components
            pass
        else:
            raise TNFRValueError(
                f"Absolute paths not allowed: {path}",
                context={"path": path_str},
                suggestion="Use allow_absolute=True if this is intentional.",
            )

    # Check for other dangerous patterns
    dangerous_patterns = [
        ("~", "Home directory expansion"),
        ("\n", "Newline character"),
        ("\r", "Carriage return"),
    ]

    for pattern, desc in dangerous_patterns:
        if pattern in path_str:
            raise TNFRValueError(
                f"{desc} not allowed in path: {path!r}",
                context={"path": path_str, "pattern": pattern},
                suggestion=f"Remove {desc.lower()} from the path.",
            )

    # Validate file extension if restrictions are specified
    if allowed_extensions is not None:
        suffix = path_obj.suffix.lower()
        allowed_lower = [ext.lower() for ext in allowed_extensions]
        if suffix not in allowed_lower:
            raise TNFRValueError(
                f"File extension {suffix!r} not allowed",
                context={
                    "path": path_str,
                    "suffix": suffix,
                    "allowed": allowed_extensions,
                },
                suggestion=f"Use one of the allowed extensions: {allowed_extensions}",
            )

    return path_obj


def resolve_safe_path(
    path: str | Path,
    base_dir: str | Path,
    *,
    must_exist: bool = False,
    allowed_extensions: Sequence[str] | None = None,
) -> Path:
    """Resolve a path and require it to stay inside a base directory.

    Parameters
    ----------
    path : str | Path
        The path to resolve (can be relative or absolute).
    base_dir : str | Path
        The base directory that the path must stay within.
    must_exist : bool, default=False
        If True, raise ValueError if the resolved path doesn't exist.
    allowed_extensions : Sequence[str] | None, default=None
        list of allowed file extensions.

    Returns
    -------
    Path
        The validated, resolved absolute path.

    Raises
    ------
    PathTraversalError
        If the resolved path escapes the base directory.
    TNFRValueError
        If the path is invalid or doesn't meet requirements.

    Examples
    --------
    >>> base = Path("/home/user/tnfr")
    >>> resolve_safe_path("config/settings.json", base)  # doctest: +SKIP
    PosixPath('/home/user/tnfr/config/settings.json')

    >>> resolve_safe_path("../../../etc/passwd", base)  # doctest: +SKIP +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    PathTraversalError: Path escapes base directory
    """
    if not path:
        raise TNFRValueError(
            "Path cannot be empty",
            context={"path": path},
            suggestion="Provide a valid file path.",
        )
    if not base_dir:
        raise TNFRValueError(
            "Base directory cannot be empty",
            context={"base_dir": base_dir},
            suggestion="Provide a valid base directory.",
        )

    # First validate the path itself
    path_obj = validate_file_path(
        path,
        allow_absolute=True,
        allowed_extensions=allowed_extensions,
    )

    # Resolve base directory to absolute path
    base_path = Path(base_dir).resolve()

    # Resolve the target path
    # If path is relative, resolve it relative to base_dir
    if not path_obj.is_absolute():
        resolved = (base_path / path_obj).resolve()
    else:
        resolved = path_obj.resolve()

    # Security check: ensure resolved path is within base directory
    try:
        resolved.relative_to(base_path)
    except ValueError as e:
        raise PathTraversalError(
            f"Path {path!r} escapes base directory {base_dir!r}",
            context={
                "path": str(path),
                "base_dir": str(base_dir),
                "resolved": str(resolved),
            },
            suggestion="Ensure the path is within the base directory.",
        ) from e

    # Check existence if required
    if must_exist and not resolved.exists():
        raise TNFRValueError(
            f"Path does not exist: {resolved}",
            context={"path": str(resolved)},
            suggestion="Ensure the file or directory exists.",
        )

    return resolved
