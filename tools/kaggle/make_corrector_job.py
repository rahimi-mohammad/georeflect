from __future__ import annotations

import argparse
import json
import os

import numpy as np

# New - 2026-11-21
KAGGLE_GPUS = {"cpu": 0, "gpu_t4x2": 2}
STAGES = {"all": ("train", "evaluate", "gates"), "train_eval": ("train", "evaluate"), "gates": ("gates",)}
INPUT_ROOT = "/kaggle/input"


# New - 2026-11-21: train the given correctors round by round, score every round on its held-out scenes, then fit the gates
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, help="job file to write, configs/kaggle/<name>.json")
    p.add_argument("--account", required=True)
    p.add_argument("--machine", choices=sorted(KAGGLE_GPUS), required=True)
    p.add_argument("--kernel-sources", nargs="*", default=[], help="kernels of this account whose outputs the job reads")
    p.add_argument("--dataset-sources", nargs="*", default=[], help="private datasets of this account, e.g. the corrector inputs")
    p.add_argument("--tuples", required=True)
    p.add_argument("--configs", nargs="+", required=True, help="trained corrector configs, one per variable")
    p.add_argument("--pipeline-configs", nargs="*", default=[],
                   help="one fit of the gates per pipeline config (what switches the correctors on, what the gates read)")
    p.add_argument("--rounds", type=int, required=True, help="rounds of the configs' splitter on these tuples")
    p.add_argument("--folds", type=int, nargs="*", default=None, help="default: all rounds")
    p.add_argument("--workers", type=int, default=2, help="training processes on a CPU machine; a GPU machine runs one per GPU")
    p.add_argument("--smoke-epochs", type=int, default=None, help="cap on the epochs, for a run that only checks the code")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--profile", action="store_true", help="training only, with the time of every function printed")
    p.add_argument("--stages", choices=sorted(STAGES), default="all",
                   help="train_eval: rounds trained and scored here, gates fit later; gates: only the gates, on the scored rounds of "
                        "the kernels in --kernel-sources")
    a = p.parse_args()
    for c in a.configs + a.pipeline_configs + [a.tuples]:
        assert os.path.isfile(c), f"no config {c}"
    assert a.pipeline_configs or "gates" not in STAGES[a.stages] or a.profile, "the gates stage needs --pipeline-configs"
    gpus = KAGGLE_GPUS[a.machine]
    device = "cuda" if gpus else "cpu"
    folds = list(range(a.rounds)) if a.folds is None else a.folds
    assert folds and all(0 <= f < a.rounds for f in folds), f"folds {folds} out of range for {a.rounds} rounds"
    configs = " ".join(a.configs)
    # New - 2026-11-22: the diagnoser's predictions and earlier checkpoints are looked for among the job's inputs
    common = f"--configs {configs} --tuples {a.tuples} --inputs-roots {INPUT_ROOT} --diagnosis-roots {INPUT_ROOT}"
    smoke = f" --smoke-epochs {a.smoke_epochs}" if a.smoke_epochs is not None else ""
    chunks = [c for c in np.array_split(np.array(folds), min(gpus or a.workers, len(folds))) if len(c)]
    # a profiled run waits for every GPU call, so each call's time is its own
    env = {"OMP_NUM_THREADS": "2", **({"CUDA_LAUNCH_BLOCKING": "1"} if a.profile else {})}
    train = [{"gpu": k if gpus else None, "env": env,
              "cmd": f"scripts/train_corrector.py {common} --init-roots {INPUT_ROOT} --out-root {{OUT}}/corrector_runs "
                     f"--folds {' '.join(map(str, c))}"
                     f"{smoke}{' --profile' if a.profile else ''} --device {device}"} for k, c in enumerate(chunks)]
    evaluate = [{"gpu": 0 if gpus else None, "cmd": f"scripts/eval_corrector.py {common} --run-root {{OUT}}/corrector_runs "
                                                    f"--out-root {{OUT}}/corrector_eval --device {device}"}]
    scored = INPUT_ROOT if a.stages == "gates" else "{OUT}/corrector_eval"
    gates = [{"gpu": None, "env": {"OMP_NUM_THREADS": "1"},
              "cmd": f"scripts/fit_gates.py --config {c} --corrector-configs {configs} --tuples {a.tuples} --eval-roots {scored} "
                     f"--diagnosis-roots {INPUT_ROOT} --out-root {{OUT}}/corrector_gates"} for c in a.pipeline_configs]
    stages = {"train": train, "evaluate": evaluate, "gates": gates}
    chosen = ("train",) if a.profile else STAGES[a.stages]
    steps = ([] if a.skip_tests else [[{"gpu": None, "cmd": "scripts/run_tests.py"}]]) + [stages[k] for k in chosen]
    assert a.kernel_sources or a.dataset_sources, "name the kernel or the dataset that holds the corrector inputs"
    job = {"account": a.account, "machine": a.machine, "internet": False, "pip": [],
           **({"kernel_sources": a.kernel_sources} if a.kernel_sources else {}),
           **({"dataset_sources": a.dataset_sources} if a.dataset_sources else {}), "steps": steps}
    with open(a.job, "w") as f:
        json.dump(job, f, indent=1)
        f.write("\n")
    print(f"wrote {a.job}: {len(a.configs)} correctors, folds {folds} in {len(chunks)} training runs on {a.machine}, "
          f"{len(steps)} steps", flush=True)


if __name__ == "__main__":
    main()
