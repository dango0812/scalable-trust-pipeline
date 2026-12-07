import io
import json
import runpy
import sys
from pathlib import Path

import pytest

from trustpipe import cli
from trustpipe.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "dango0812-github-nickname.txt"


def test_python_dash_m_runs_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "trustpipe",
        "--lake",
        str(tmp_path),
        "ingest",
        str(SAMPLE),
        "--source-uri",
        "https://github.com/dango0812",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("trustpipe", run_name="__main__")
    assert exit_info.value.code == 0
    assert '"stage": "bronze.ingest"' in capsys.readouterr().out


@pytest.mark.parametrize("code_page", ["cp949", "cp1252", "ascii"])
def test_the_report_is_utf8_whatever_the_code_page_of_the_pipe(
    monkeypatch: pytest.MonkeyPatch, code_page: str
) -> None:
    # A Windows pipe gets the ANSI code page; none of these three can encode this report.
    report = {"stage": "index.search", "hits": ["제42조 국회의원의 임기 ✓ café"]}
    monkeypatch.setitem(cli.COMMANDS, "verify", lambda args: dict(report))
    piped = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(piped, encoding=code_page))
    assert main(["verify"]) == 0
    sys.stdout.flush()
    printed = json.loads(piped.getvalue().decode("utf-8"))
    assert {key: printed[key] for key in report} == report


def test_a_usage_error_is_utf8_too(monkeypatch: pytest.MonkeyPatch) -> None:
    piped = io.BytesIO()
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(piped, encoding="cp1252"))
    with pytest.raises(SystemExit) as exit_info:
        main(["임기는 ✓"])
    sys.stderr.flush()
    assert exit_info.value.code == 2
    assert "invalid choice: '임기는 ✓'" in piped.getvalue().decode("utf-8")


def test_a_stream_that_is_not_a_text_file_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(cli.COMMANDS, "verify", lambda args: {"stage": "lake.verify"})
    captured = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured)
    assert main(["verify"]) == 0
    assert json.loads(captured.getvalue())["stage"] == "lake.verify"
