from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np


# New - 2026-11-15: where each platform mounts the jobs' inputs, and the job header it expects
INPUT_ROOTS = {"kaggle": "/kaggle/input", "vision": "{IN}"}
# New - 2026-11-20: Kaggle machines and the GPUs each one gives to the training runs of a step
KAGGLE_GPUS = {"cpu": 0, "gpu_t4x2": 2}


def kaggle_header(a) -> dict:
    # New - 2026-11-27: the tables may come from earlier kernels alone
    assert a.account and (a.dataset_sources or a.kernel_sources), "kaggle jobs need --account and --dataset-sources or --kernel-sources"
    # New - 2026-11-19: earlier kernels as inputs, e.g. the one whose checkpoints are scored again
    return {"account": a.account, "machine": a.machine, "internet": False, "pip": [],
            **({"dataset_sources": a.dataset_sources} if a.dataset_sources else {}),
            **({"kernel_sources": a.kernel_sources} if a.kernel_sources else {})}


def vision_header(a) -> dict:
    assert a.inputs and a.time, "vision jobs need --inputs and --time"
    return {"resources": {"gpus": 1, "cpus_per_gpu": 14, "time": a.time}, "setup_env": False, "inputs": a.inputs}


HEADERS = {"kaggle": kaggle_header, "vision": vision_header}


# New - 2026-11-12
def roots(flag: str, root: str) -> str:
    return f"{flag} {root}"


# New - 2026-11-12
def mlp_steps(config: str, tuples: str, rounds: int, workers: int, root: str, gpus: int) -> List[list]:
    common = f"--config {config} --tuples {tuples} {roots('--errors-roots', root)} {roots('--evidence-roots', root)}"
    chunks = [c for c in np.array_split(np.arange(rounds), min(workers, rounds)) if len(c)]
    # New - 2026-11-20: with GPUs the training processes are dealt over them, and training and scoring run on cuda
    device = "cuda" if gpus else "cpu"
    # New - 2026-11-15: one thread per training process; the processes share the cores
    train = [{"gpu": k % gpus if gpus else None, "env": {"OMP_NUM_THREADS": "1"},
              "cmd": f"scripts/train_diagnoser.py {common} --out-root {{OUT}}/diagnoser_runs "
                     f"--fold {' '.join(map(str, c))} --device {device}"} for k, c in enumerate(chunks)]
    evaluate = [{"gpu": 0 if gpus else None, "cmd": f"scripts/eval_diagnoser.py {common} --run-root {{OUT}}/diagnoser_runs "
                                                    f"--out-root {{OUT}}/diagnoser_eval --split test --device {device}"}]
    return [train, evaluate]


# New - 2026-11-12
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, help="job file to write, configs/<platform>/<name>.json")
    p.add_argument("--platform", choices=sorted(HEADERS), default="kaggle")
    p.add_argument("--account", help="kaggle")
    p.add_argument("--machine", choices=sorted(KAGGLE_GPUS), default="cpu", help="kaggle: the MLP runs use its GPUs, if it has any")
    p.add_argument("--dataset-sources", nargs="+", help="kaggle: private datasets holding the errors and evidence tables")
    p.add_argument("--kernel-sources", nargs="*", default=[], help="kaggle: earlier kernels whose outputs the job reads")
    p.add_argument("--inputs", nargs="+", help="vision: earlier jobs (or uploaded tables) holding the errors and evidence tables")
    p.add_argument("--time", help="vision: Slurm wall time")
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs read together")
    p.add_argument("--rounds", type=int, required=True, help="rounds of the MLP configs' splitter on these tuples")
    p.add_argument("--workers", type=int, default=4, help="parallel training processes; Kaggle CPU machines have 4 cores")
    p.add_argument("--mlp-configs", nargs="*", default=[])
    p.add_argument("--tree-configs", nargs="*", default=[])
    p.add_argument("--analysis-configs", nargs="*", default=[])
    p.add_argument("--existing-checkpoint-configs", nargs="*", default=[],
                   help="MLP configs whose checkpoints are already under the inputs; scored with the current code, not trained")
    a = p.parse_args()
    for c in a.mlp_configs + a.tree_configs + a.analysis_configs + a.existing_checkpoint_configs + a.tuples:
        assert os.path.isfile(c), f"no config {c}"
    root, tuples = INPUT_ROOTS[a.platform], " ".join(a.tuples)
    data = f"{roots('--errors-roots', root)} {roots('--evidence-roots', root)}"
    steps = [[{"gpu": None, "cmd": "scripts/run_tests.py"}]]
    gpus = KAGGLE_GPUS[a.machine] if a.platform == "kaggle" else 0
    for c in a.mlp_configs:
        steps += mlp_steps(c, tuples, a.rounds, a.workers, root, gpus)
    # trees and the analysis fit multithreaded models, one run per step
    steps += [[{"gpu": None, "cmd": f"scripts/run_tree_diagnoser.py --config {c} --tuples {tuples} {data} "
                                    f"--out-root {{OUT}}/diagnoser_trees --split test"}] for c in a.tree_configs]
    steps += [[{"gpu": None, "cmd": f"scripts/analyze_diagnosis.py --config {c} --tuples {tuples} {data} "
                                    f"--out-root {{OUT}}/analysis"}] for c in a.analysis_configs]
    # New - 2026-11-19: last, so a missing checkpoint cannot stop the runs above
    steps += [[{"gpu": None, "cmd": f"scripts/eval_diagnoser.py --config {c} --tuples {tuples} {data} --run-root {root} "
                                    f"--out-root {{OUT}}/diagnoser_eval_of_existing_checkpoints --split test --device cpu"}]
              for c in a.existing_checkpoint_configs]
    job = {**HEADERS[a.platform](a), "steps": steps}
    with open(a.job, "w") as f:
        json.dump(job, f, indent=1)
        f.write("\n")
    print(f"wrote {a.job}: {len(a.mlp_configs)} MLP, {len(a.tree_configs)} tree, {len(a.analysis_configs)} analysis configs, "
          f"{len(steps)} steps", flush=True)


if __name__ == "__main__":
    main()
