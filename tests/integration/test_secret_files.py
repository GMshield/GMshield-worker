"""Security report F17 part A: the row the unit tests cannot run. The test stage runs as root, which reads a file of
mode 000; this stage runs as the unprivileged user 10001, as the worker does, so the unreadable file is refused here.

Run by the Dockerfile's `integration` stage, never by the unit test run.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gmshield_worker.settings import WORKER_CREDENTIAL, SettingsRefused, read_secret_files


def test_a_secret_file_that_cannot_be_read_is_refused_by_name(tmp_path: Path) -> None:
    path = tmp_path / WORKER_CREDENTIAL
    path.write_text("value-never-printed\n", encoding="utf-8")
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip("root reads a file of mode 000")
    with pytest.raises(SettingsRefused) as refused:
        read_secret_files({}, tmp_path)
    assert (refused.value.reason, refused.value.settings) == ("setting.file_unusable", [WORKER_CREDENTIAL])
    assert "never-printed" not in str(refused.value)
