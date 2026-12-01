"""Path confinement shared by the gemini-style file tools."""

from pathlib import Path

from openhands.sdk.utils.path import resolves_within


class WorkspacePathError(ValueError):
    """Raised when a tool path resolves outside its workspace."""


def resolve_workspace_path(workspace_root: Path, file_path: str) -> Path:
    """Resolve ``file_path`` under ``workspace_root`` or reject it.

    Absolute paths are allowed only when they still resolve inside the
    workspace. Symlinks are resolved before the check, so a link that points
    outside cannot escape.
    """
    root = workspace_root.expanduser().resolve()
    candidate = (
        (root / file_path).expanduser().resolve()
        if not Path(file_path).is_absolute()
        else Path(file_path).expanduser().resolve()
    )
    if not resolves_within(candidate, root):
        raise WorkspacePathError(f"Path escapes the workspace: {file_path}")
    return candidate
