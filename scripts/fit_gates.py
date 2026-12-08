from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import pandas as pd

from georeflect.data.locate import TEXT_COLUMNS, config_name, find_files
from georeflect.diagnosis_analysis import THRESHOLD_KINDS, VARIABLES
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.gate import GateConfig, calibration_table, cross_fit, reduced, risk_coverage, usable_rows
from georeflect.trained_correctors.pipeline import (PipelineConfig, attach_diagnosis, diagnosis_columns, diagnosis_quality,
                                                    load_diagnosis, switch_rows)
from georeflect.trained_correctors.tables import chain_table, summarize_examples, summarize_pipeline
from georeflect.trained_correctors.training import TrainedCorrectorConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWITCH = "switch_on"


# New - 2026-11-21: one gate per corrector, fit round by round on the held-out rows of the other rounds; then the tables with the gates applied
# New - 2026-11-22: a pipeline config says what switches the correctors on (true labels, the diagnoser's flags, everywhere) and what the gates read
# New - 2026-12-05: the scored rows of one tuples set, read from every run that scored some of its rounds
def scored_rows(eval_roots, cname: str, tuples_name: str):
    sources = find_files(eval_roots, cname, tuples_name, "examples.csv")
    assert sources, f"no '{cname}/{tuples_name}/examples.csv' under {eval_roots}; run scripts/eval_corrector.py for this config first"
    scored = pd.concat([pd.read_csv(f, dtype=TEXT_COLUMNS) for f in sources], ignore_index=True)
    keys = [c for c in ("scene", "tuple_name", "view_i", "view_j", "view") if c in scored.columns]
    assert not scored.duplicated(keys).any(), f"{sources} score the same rows twice; give each round to one run only"
    return scored, sources


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="pipeline config")
    p.add_argument("--corrector-configs", nargs="+", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--eval-roots", nargs="+", required=True,
                   help="searched recursively for <corrector config>/<tuples>/examples.csv of scripts/eval_corrector.py; several runs "
                        "that scored different rounds are read together")
    p.add_argument("--diagnosis-roots", nargs="*", default=[],
                   help="searched recursively for <diagnoser config>/<tuples>/test/predictions.csv of scripts/eval_diagnoser.py")
    p.add_argument("--out-root", required=True)
    # New - 2026-12-05
    p.add_argument("--fit-tuples", default=None,
                   help="transfer: tuples config whose scored rows fit and calibrate the gates; the rows of --tuples are only scored")
    a = p.parse_args()
    cfg = PipelineConfig.from_json(a.config)
    gcfg = GateConfig.from_json(os.path.join(REPO, "configs", "gates", f"{cfg.gate}.json"))
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    root = os.path.join(a.out_root, name, tuples_name)
    diagnosis = load_diagnosis(a.diagnosis_roots, cfg.spec(), tuples_name) if cfg.diagnosis else None
    fit_name = config_name(a.fit_tuples) if a.fit_tuples else None
    fit_diagnosis = load_diagnosis(a.diagnosis_roots, cfg.spec(), fit_name) if cfg.diagnosis and fit_name else None
    tables, summaries, quality, thresholds = {}, [], [], None
    for path in a.corrector_configs:
        ccfg, cname = TrainedCorrectorConfig.from_json(path), config_name(path)
        v = ccfg.variable
        assert v not in tables, f"two configs for the {v} corrector; give one per variable"
        scored, sources = scored_rows(a.eval_roots, cname, tuples_name)
        th = THRESHOLD_KINDS[ccfg.thresholds["kind"]](None, ccfg.thresholds)
        assert thresholds is None or thresholds.values() == th.values(), "the corrector configs use different cutoffs"
        thresholds, cutoff = th, th.of(v)
        # 1. the diagnosis of every row, and the rows the corrector is switched on for
        if diagnosis is not None:
            scored = attach_diagnosis(scored, diagnosis, v, cfg.spec())
            quality.append({"variable": v, **diagnosis_quality(scored)})
        scored[SWITCH] = switch_rows(scored, cfg.switch)
        # 2. the gate of every round, fit on the switched-on rows of the other rounds, 3. its score on the round's held-out rows
        extra = diagnosis_columns(scored) if cfg.gate_reads_diagnosis() else []
        if fit_name:
            # New - 2026-12-05: transfer: the gates of each round are the ones fit on the other tuples set's rows
            fit, fit_sources = scored_rows(a.eval_roots, cname, fit_name)
            if fit_diagnosis is not None:
                fit = attach_diagnosis(fit, fit_diagnosis, v, cfg.spec())
            fit[SWITCH] = switch_rows(fit, cfg.switch)
            both = pd.concat([fit.assign(fit_row=1), scored.assign(fit_row=0)], ignore_index=True)
            examples, gates = cross_fit(both, gcfg, SWITCH, extra, fit_column="fit_row")
            examples = examples[examples.fit_row == 0].drop(columns="fit_row").reset_index(drop=True)
            sources = sources + fit_sources
        else:
            examples, gates = cross_fit(scored, gcfg, SWITCH, extra)
        out = os.path.join(root, cname)
        os.makedirs(out, exist_ok=True)
        examples.to_csv(os.path.join(out, "examples.csv"), index=False)
        gates.to_csv(os.path.join(out, "gates.csv"), index=False)
        on = examples[usable_rows(examples) & (examples[SWITCH].to_numpy() == 1)]
        score, before, after = (on[c].to_numpy(float) for c in ("gate_score", "error_before", "error_after"))
        grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
        risk_coverage(score, before, after, cutoff, grid).to_csv(os.path.join(out, "risk_coverage.csv"), index=False)
        calibration, ece = calibration_table(score, reduced(on))
        calibration.to_csv(os.path.join(out, "calibration.csv"), index=False)
        summarize_examples(examples, v, ccfg.corrector, cutoff).to_csv(os.path.join(out, "summary.csv"), index=False)
        summary = summarize_pipeline(examples, v, ccfg.corrector, cutoff, SWITCH)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(run_metadata(a.config, {"pipeline": dataclasses.asdict(cfg), "gate": dataclasses.asdict(gcfg),
                                              "corrector_config": cname, "tuples": tuples_name, "cutoff": cutoff,
                                              "expected_calibration_error": ece, "examples": sources,
                                              "rounds": int(scored.fold.nunique()), "gate_inputs": gates.attrs.get("features"),
                                              "gate_parameters": int(gates.parameters.max())}, gcfg.seed), f, indent=1)
        print(json.dumps({"variable": v, "switched_on_rows": len(on), "expected_calibration_error": round(ece, 4),
                          "thresholds": [round(float(t), 3) for t in gates.threshold]}), flush=True)
        tables[v], summaries = examples, summaries + [summary]
    # 4. all correctors side by side, and the four together
    os.makedirs(root, exist_ok=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(os.path.join(root, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)
    if quality:
        pd.DataFrame(quality).to_csv(os.path.join(root, "diagnosis_quality.csv"), index=False)
        print(pd.DataFrame(quality).to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)
    if set(tables) == set(VARIABLES):
        chain = chain_table(tables, thresholds, SWITCH)
        chain.to_csv(os.path.join(root, "chain.csv"), index=False)
        print(chain.to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)
    else:
        print(f"no chain table: it needs one config per variable, got {sorted(tables)}", flush=True)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {"pipeline": dataclasses.asdict(cfg), "gate": dataclasses.asdict(gcfg), "tuples": tuples_name,
                                          "corrector_configs": [config_name(c) for c in a.corrector_configs]}, gcfg.seed), f, indent=1)


if __name__ == "__main__":
    main()
