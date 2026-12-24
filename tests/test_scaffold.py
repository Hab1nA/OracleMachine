import socsim
from socsim.cli import main


def test_version():
    assert socsim.__version__ == "0.1.0"


def test_cli_help_lists_commands(capsys):
    try:
        main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    out = capsys.readouterr().out
    for cmd in ("validate", "run", "replay", "proposal", "sensitivity"):
        assert cmd in out
