"""Check the commands readers copy from the validation and freeze guides."""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOBS = ("w1", "w2", "w3", "w4")
OFFLINE_CALLS = ["plan:plan", "plan:validate-plan"] + [
    f"{job}:{stage}" for job in JOBS for stage in ("prepare", "validate")
]
REMOTE_CALLS = [f"{job}:{stage}" for job in JOBS for stage in ("submit", "download", "verify")]

# Replace uv at the process boundary so the published shell functions and loops
# run as written, without starting training or contacting Kaggle.
MOCK_UV = """
uv() {
  while [ "$1" != python ]; do
    shift || return 99
  done
  shift
  if [ "$1" = -m ]; then
    job=plan
    stage="$3"
  else
    job=$(basename "$(dirname "$3")")
    stage="$4"
  fi
  printf '%s:%s\\n' "$job" "$stage"
  if [ "$job:$stage" = "$failing_call" ]; then
    return 42
  fi
}
"""


def _bash_blocks(guide):
    contents = (ROOT / "docs" / guide).read_text(encoding="utf-8")
    return re.findall(r"^\x60{3}bash\n(.*?)^\x60{3}$", contents, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize(("shell", "flags"), [("bash", ["--noprofile", "--norc"]), ("zsh", ["-f"])])
@pytest.mark.parametrize(
    ("run_remote", "failing_call"),
    [
        (False, ""),
        (False, "plan:plan"),
        (False, "plan:validate-plan"),
        (False, "w2:prepare"),
        (False, "w2:validate"),
        (True, ""),
        (True, "w2:submit"),
        (True, "w2:download"),
        (True, "w2:verify"),
    ],
)
def test_validation_recipe_returns_failed_stage_status(
    shell, flags, run_remote, failing_call, tmp_path
):
    if shutil.which(shell) is None:
        pytest.skip(f"requires {shell}")

    blocks = _bash_blocks("validation-workflow.md")
    [offline] = [block for block in blocks if "finmath.validation_jobs plan " in block]
    work = tmp_path / "validation jobs"
    for job in JOBS:
        config = work / "jobs" / job / "training-job.json"
        config.parent.mkdir(parents=True)
        config.touch()

    recipe = offline
    expected_calls = OFFLINE_CALLS
    if run_remote:
        [remote] = [block for block in blocks if ' "$cfg" submit ' in block]
        recipe += remote
        expected_calls = OFFLINE_CALLS + REMOTE_CALLS

    result = subprocess.run(
        [
            shell,
            *flags,
            "-c",
            MOCK_UV + recipe + 'recipe_rc=$?\nprintf "caller resumed\\n"\nexit "$recipe_rc"\n',
        ],
        cwd=ROOT,
        env={**os.environ, "work": str(work), "failing_call": failing_call},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if failing_call:
        expected_calls = expected_calls[: expected_calls.index(failing_call) + 1]

    assert result.returncode == (42 if failing_call else 0), result.stderr
    assert result.stdout.splitlines() == [*expected_calls, "caller resumed"]


def test_research_freeze_recipe_selects_locked_release_group():
    [recipe] = [block for block in _bash_blocks("freeze-fixture.md") if " --release " in block]
    args = shlex.split(recipe.replace("\\\n", ""))
    assert args[:2] == ["uv", "run"]
    options = args[2 : args.index("python")]
    assert "--no-sync" not in options
    assert "--locked" in options
    assert ("--group", "release") in zip(options, options[1:], strict=False)
