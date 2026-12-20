"""Check experiment commands and dependencies without launching training."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).parents[1]


@pytest.fixture
def compose_command(tmp_path):
    """Capture the actual trainer arguments and resolve them against the repo configs."""
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > command.txt\n')
    python.chmod(0o700)

    def run(*args, **env):
        subprocess.run(
            ["bash", ROOT / "scripts" / args[0], *args[1:]],
            cwd=tmp_path,
            env={"IN_DOCKER": "1", "PATH": f"{tmp_path}:{os.defpath}", **env},
            check=True,
        )
        _, config_name, *overrides = (tmp_path / "command.txt").read_text().splitlines()
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
            return compose(config_name=config_name.split("=")[1], overrides=overrides)

    return run


def test_llama_finetune_composes_trainer_config(compose_command):
    config = compose_command("finetune.sh", "--llama")
    assert config.trainer.handler == "FinetuneTrainer"
    assert config.trainer.args.remove_unused_columns is False


def test_ablation_forwards_public_bound_only_when_needed(compose_command):
    script = "experiments/expC/01_run_ablation.sh"
    with pytest.raises(subprocess.CalledProcessError):
        compose_command(script, "--config", "full")
    noisy = compose_command(script, "--config", "full", DELTA_CERT="2.5")
    assert noisy.trainer.method_args.delta_cert_public == 2.5
    removal = compose_command(script, "--config", "removal")
    assert removal.trainer.method_args.epsilon == 0


@pytest.mark.parametrize("failure", ["finetune", "lmcleaner_epoch1", None])
def test_scheduler_finishes_and_skips_failed_dependency_chains(tmp_path, failure):
    scripts = tmp_path / "scripts" / "experiments"
    scripts.mkdir(parents=True)
    runner = scripts / "run_all.py"
    shutil.copyfile(ROOT / "scripts/experiments/run_all.py", runner)
    tasks = [
        "finetune",
        "lmcleaner_epoch1",
        "baseline_epoch1",
        "eval_tofu",
        "eval_tofu_mia",
    ]
    for index, task in enumerate(tasks, start=1):
        (scripts / f"{index:02d}_{task}.sh").write_text(
            f"exit {7 if task == failure else 0}\n"
        )

    result = subprocess.run(
        [sys.executable, str(runner), "--gpus", "0,1", "--epochs", "1"],
        cwd=tmp_path,
        timeout=10,
        check=False,
    )

    assert result.returncode == (1 if failure else 0)
    reports = json.loads((tmp_path / "saves/scheduler_logs/results.json").read_text())
    expected = {
        "finetune": ["failed", "skipped", "skipped", "skipped", "skipped"],
        "lmcleaner_epoch1": ["completed", "failed", "completed", "skipped", "skipped"],
        None: ["completed"] * 5,
    }
    assert [reports[name]["status"] for name in tasks] == expected[failure]
