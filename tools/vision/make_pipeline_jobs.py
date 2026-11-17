from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TESTS = [{"gpu": None, "cmd": "scripts/run_tests.py"}]


def stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def write(path: str, job: dict) -> None:
    with open(path, "w") as f:
        json.dump(job, f, indent=1)
        f.write("\n")
    print(f"wrote {path}: {len(job['steps'])} steps, {job['resources']}", flush=True)


# New - 2026-11-15: prepare + tuples, backbone, errors + evidence as three dependent VISION jobs
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="job name prefix, from the defining values, e.g. scannetpp_518_frames_300_count_200")
    p.add_argument("--prepare", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--errors", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--raw-subdir", required=True, help="folder under the cluster raw root holding this dataset")
    p.add_argument("--prep-parts", type=int, required=True, help="parallel prepare + tuple processes; one manifest each")
    p.add_argument("--backbone-gpus", type=int, required=True, help="one backbone shard per GPU")
    p.add_argument("--evidence-shards", type=int, required=True, help="parallel evidence processes beside the error run")
    p.add_argument("--reference-tuples-per-group", type=int, required=True, help="evidence on the reference, sanity check")
    p.add_argument("--setup-job", required=True, help="the job that builds the environment; the first job waits for it")
    p.add_argument("--cpu-gpus", type=int, default=1, help="GPUs held by CPU jobs; VISION gives 14 cores per GPU")
    p.add_argument("--times", nargs=3, required=True, metavar=("PREP", "BACKBONE", "EVAL"), help="Slurm wall times")
    a = p.parse_args()
    for c in (a.prepare, a.tuples, a.backbone, a.errors, a.evidence):
        assert os.path.isfile(c), f"no config {c}"
    with open(a.prepare) as f:
        scenes = json.load(f)["scenes"]
    cores = 14 * a.cpu_gpus
    assert a.prep_parts <= len(scenes) and a.prep_parts <= cores and a.evidence_shards + 1 <= cores
    names = {k: f"{a.name}_{k}" for k in ("prep", "backbone", "eval")}

    # 1. prepare: scenes dealt round-robin to parts; each part also builds its own tuple manifest
    threads = {"OMP_NUM_THREADS": str(cores // a.prep_parts)}
    parts = [scenes[k::a.prep_parts] for k in range(a.prep_parts)]
    prepare = [{"gpu": None, "env": threads,
                "cmd": f"scripts/prepare_scenes.py --config {a.prepare} --data-root {{OUT}}/part_{k}/data "
                       f"--raw-root {{RAW}}/{a.raw_subdir} --scenes {' '.join(s)}"} for k, s in enumerate(parts)]
    tuples = [{"gpu": None, "env": threads,
               "cmd": f"scripts/build_tuples.py --config {a.tuples} --data-roots {{OUT}}/part_{k}/data "
                      f"--out-root {{OUT}}/part_{k}/data"} for k in range(a.prep_parts)]
    write(os.path.join(ROOT, "configs", "vision", f"{names['prep']}.json"),
          {"resources": {"gpus": a.cpu_gpus, "cpus_per_gpu": 14, "time": a.times[0]}, "setup_env": False,
           "inputs": [a.setup_job],
           "steps": [TESTS, prepare, tuples]})

    # 2. backbone: one shard per GPU
    shards = [{"gpu": k, "cmd": f"scripts/run_backbone.py --config {a.backbone} --tuples {a.tuples} --data-roots {{IN}} "
                                f"--out-root {{OUT}}/backbone --shard {k} --num-shards {a.backbone_gpus}"}
              for k in range(a.backbone_gpus)]
    write(os.path.join(ROOT, "configs", "vision", f"{names['backbone']}.json"),
          {"resources": {"gpus": a.backbone_gpus, "cpus_per_gpu": 14, "time": a.times[1]}, "setup_env": False,
           "inputs": [names["prep"]], "steps": [TESTS, shards]})

    # 3. errors and evidence, one thread per process
    one = {"OMP_NUM_THREADS": "1"}
    errors = {"gpu": None, "env": one, "cmd": f"scripts/measure_errors.py --config {a.errors} --tuples {a.tuples} "
                                              f"--backbone-roots {{IN}} --data-roots {{IN}} --out-root {{OUT}}/errors"}
    evidence = [{"gpu": None, "env": one,
                 "cmd": f"scripts/compute_evidence.py --config {a.evidence} --tuples {a.tuples} --source backbone "
                        f"--backbone-roots {{IN}} --data-roots {{IN}} --out-root {{OUT}}/evidence_shard_{k} "
                        f"--shard {k} --num-shards {a.evidence_shards}"} for k in range(a.evidence_shards)]
    reference = [{"gpu": None, "cmd": f"scripts/compute_evidence.py --config {a.evidence} --tuples {a.tuples} --source reference "
                                      f"--data-roots {{IN}} --out-root {{OUT}}/evidence_reference "
                                      f"--max-tuples-per-group {a.reference_tuples_per_group}"}]
    write(os.path.join(ROOT, "configs", "vision", f"{names['eval']}.json"),
          {"resources": {"gpus": a.cpu_gpus, "cpus_per_gpu": 14, "time": a.times[2]}, "setup_env": False,
           "inputs": [names["prep"], names["backbone"]], "steps": [TESTS, [errors] + evidence, reference]})


if __name__ == "__main__":
    main()
