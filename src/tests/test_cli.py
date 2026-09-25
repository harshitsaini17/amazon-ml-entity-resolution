import subprocess
import sys

import pytest

from src.run import build_parser


def _run(*args):
    return subprocess.run([sys.executable, "-m", "src.run", *args],
                          capture_output=True, text=True)


def test_help_lists_every_flag():
    r = _run("--help")
    assert r.returncode == 0
    for token in ("--stage", "--verify", "--split", "--mode", "--report"):
        assert token in r.stdout


def test_unknown_stage_is_rejected():
    assert _run("--stage", "7", "--split", "train").returncode != 0


def test_unknown_split_is_rejected():
    assert _run("--stage", "0", "--split", "holdout").returncode != 0


def test_no_action_is_rejected():
    r = _run()
    assert r.returncode != 0
    assert "one of --stage" in r.stderr


def test_parser_defaults_are_train_and_dev():
    args = build_parser().parse_args(["--stage", "0"])
    assert args.split == "train" and args.mode == "dev"


def test_stage_2b_is_a_valid_choice():
    args = build_parser().parse_args(["--stage", "2b", "--mode", "full"])
    assert args.stage == "2b" and args.mode == "full"


@pytest.mark.parametrize("stage", ["0", "1", "2", "2b"])
def test_every_stage_has_a_verify_choice(stage):
    assert build_parser().parse_args(["--verify", stage]).verify == stage
