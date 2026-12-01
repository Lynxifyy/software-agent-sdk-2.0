"""All gemini-style file tools must stay inside their workspace."""

import pytest

from openhands.tools.gemini.edit.definition import EditAction
from openhands.tools.gemini.edit.impl import EditExecutor
from openhands.tools.gemini.list_directory.definition import ListDirectoryAction
from openhands.tools.gemini.list_directory.impl import ListDirectoryExecutor
from openhands.tools.gemini.read_file.definition import ReadFileAction
from openhands.tools.gemini.read_file.impl import ReadFileExecutor
from openhands.tools.gemini.write_file.definition import WriteFileAction
from openhands.tools.gemini.write_file.impl import WriteFileExecutor


@pytest.fixture
def outside_file(tmp_path):
    path = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    path.write_text("secret\n")
    return path


def test_write_file_rejects_absolute_path_outside_workspace(tmp_path, outside_file):
    executor = WriteFileExecutor(workspace_root=str(tmp_path))

    obs = executor(WriteFileAction(file_path=str(outside_file), content="overwritten"))

    assert obs.is_error
    assert "escapes the workspace" in obs.text
    assert outside_file.read_text() == "secret\n"


def test_read_file_rejects_absolute_path_outside_workspace(tmp_path, outside_file):
    executor = ReadFileExecutor(workspace_root=str(tmp_path))

    obs = executor(ReadFileAction(file_path=str(outside_file)))

    assert obs.is_error
    assert "escapes the workspace" in obs.text
    assert obs.file_content == ""


def test_edit_rejects_absolute_path_outside_workspace(tmp_path, outside_file):
    executor = EditExecutor(workspace_root=str(tmp_path))

    obs = executor(
        EditAction(file_path=str(outside_file), old_string="secret", new_string="pwned")
    )

    assert obs.is_error
    assert "escapes the workspace" in obs.text
    assert outside_file.read_text() == "secret\n"


def test_list_directory_rejects_path_outside_workspace(tmp_path, outside_file):
    executor = ListDirectoryExecutor(workspace_root=str(tmp_path))

    obs = executor(ListDirectoryAction(dir_path=str(outside_file.parent)))

    assert obs.is_error
    assert "escapes the workspace" in obs.text


def test_symlink_escape_is_rejected(tmp_path, outside_file):
    link = tmp_path / "link.txt"
    link.symlink_to(outside_file)
    executor = ReadFileExecutor(workspace_root=str(tmp_path))

    obs = executor(ReadFileAction(file_path=str(link)))

    assert obs.is_error
    assert "escapes the workspace" in obs.text
