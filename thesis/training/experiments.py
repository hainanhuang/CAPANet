"""Materialize the experiment queue without guessing result-dependent settings."""
import copy
import json
from pathlib import Path

from .common import object_hash, sha256, write_json
from .config import resolve_config


PROTOCOL = "P-3090-source-v1"
CORE_PROTOCOL = "P-3090-core-v1"
CORE_RUNS = ("TR01", "TR02", "TR03", "TR05", "TR06", "TR07")
CATALOG_PATH = Path(__file__).with_name("experiment_catalog.json")
FORMAL_TRAIN = dict(total_updates=250000, patch_size=64, effective_batch=64, microbatch=1,
    augment=True, loss="l1", lr=2e-4, min_lr=0.0, betas=[0.9, 0.99], eps=1e-8,
    weight_decay=0.0, validate_every=2500, save_every=25000, diagnostics_every=100,
    bootstrap_count=32, center_updates=True, deterministic=True, tf32=False,
    scheduler=dict(type="multistep", milestones=[125000, 200000, 225000, 237500], gamma=0.5),
    checkpoint_retention="anchors_and_latest")


def catalog():
    value = json.loads(CATALOG_PATH.read_text())
    if value["schema"] != "sr-experiment-catalog-v1" or value["protocol_version"] != PROTOCOL:
        raise ValueError("unsupported experiment catalog")
    rows = value["runs"]
    if len(rows) != 26 or {r["run_id"] for r in rows} != {f"TR{i:02d}" for i in range(1, 27)}:
        raise ValueError("catalog must contain the 26 unique planned runs")
    return value


def _compatible_source(config, source):
    source = resolve_config(source)
    if (source["purpose"] != "formal" or source["protocol_version"] != config["protocol_version"] or
            source["train"] != config["train"] or
            source["model"]["factory"] != config["model"]["factory"] or
            source["model"]["shared_initialization"] != config["model"]["shared_initialization"] or
            source["model"]["scale"] != 4 or source["seed"] != 3407 or source["model"]["overrides"]):
        raise ValueError("dependency source differs from locked protocol/factory/backbone")


def build_config(row, *, microbatch=1, factory="thesis.training.model:build_r1",
                 selected_variant=None, ffn_dim=None, dependencies=None):
    variant = row["variant"]
    if row["requires_selection"] and selected_variant not in ("R1-B", "R1-C"):
        raise ValueError("R1-S selection unresolved")
    if variant == "R1-S":
        variant = selected_variant
    overrides = copy.deepcopy(row.get("overrides", {}))
    if variant == "FFN":
        if ffn_dim not in (98, 100, 103, 104, 112):
            raise ValueError("FFN width calibration unresolved")
        overrides.update(base_ffn_dim=96, delta_m=ffn_dim-96, ffn_dim=ffn_dim)
    if variant == "R2":
        overrides.update(coarse_scale=2, coarse_dim=24, gate_init=0.1)
    elif variant == "Fuse":
        overrides.update(coarse_scale=2, coarse_dim=24, b_init=0.1)
    train = copy.deepcopy(FORMAL_TRAIN)
    train["microbatch"] = microbatch
    if type(microbatch) is not int or microbatch not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("formal microbatch must divide effective batch64")
    return resolve_config(dict(schema="sr-experiment-v2", run_id=row["run_id"],
        protocol_version=PROTOCOL, purpose="formal", seed=row["seed"], train=train,
        model=dict(factory=factory, variant=variant, scale=row["scale"], overrides=overrides,
                   base_variant=selected_variant if variant in ("R2", "FFN", "Fuse", "R1-fixed-ranking") else None,
                   shared_initialization="global-layer-v1"),
        experiment=dict(experiment_id=row["experiment_id"], catalog_sha256=sha256(CATALOG_PATH),
                        initialization="scratch", checkpoint_rule="final_successful_update",
                        conditional_claim=row.get("conditional_claim"), dependencies=dependencies or {})))


def prepare(output, *, selection=None, calibration=None, microbatch=1,
            factory="thesis.training.model:build_r1", include_mechanisms=False):
    from .decisions import load_selection, load_calibration
    selected = load_selection(selection) if selection else None
    calibrated = load_calibration(calibration, selection=selection) if calibration else None
    if calibrated and selected is None:
        raise ValueError("calibration requires its matching selection record")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("prepare output must be empty; use a new configuration release")
    deps = {}
    for name, path in (("selection", selection), ("calibration", calibration)):
        if path:
            deps[name] = dict(path=str(Path(path).resolve()), sha256=sha256(path))
    rows, configs = [], []
    for row in catalog()["runs"]:
        reasons = []
        if row.get("conditional_claim") and not include_mechanisms:
            reasons.append("conditional mechanism claim not enabled; use --include-mechanisms")
        if row["requires_selection"] and selected is None:
            reasons.append("await R1-B/C final validation selection")
        if row["requires_calibration"] and calibrated is None:
            reasons.append("await FFN/R2 latency calibration")
        item = dict(row, status="blocked" if reasons else "ready", reasons=reasons, config=None)
        if not reasons:
            own_deps = {}
            if row["requires_selection"]:
                own_deps["selection"] = deps["selection"]
            if row["requires_calibration"]:
                own_deps["calibration"] = deps["calibration"]
            config = build_config(row, microbatch=microbatch, factory=factory,
                selected_variant=selected["selected_variant"] if selected else None,
                ffn_dim=calibrated["ffn_dim"] if calibrated else None, dependencies=own_deps)
            if row["requires_selection"]:
                _compatible_source(config, selected["source_config"])
            item.update(config=f"{row['run_id']}.json", config_sha256=object_hash(config))
            configs.append((item["config"], config))
        rows.append(item)
    return _write_release(output, PROTOCOL, rows, configs)


def _write_release(output, protocol, rows, configs):
    output.mkdir(parents=True, exist_ok=True)
    for name, config in configs:
        write_json(output / name, config)
    report = dict(schema="sr-prepared-queue-v1", protocol_version=protocol,
                  catalog_sha256=sha256(CATALOG_PATH), runs=rows,
                  ready=sum(r["status"] == "ready" for r in rows),
                  blocked=sum(r["status"] != "ready" for r in rows),
                  note="Configuration readiness only; no training is launched or experiment marked complete.")
    write_json(output / "queue.json", report)
    return report


def _core_config(row, microbatch, factory):
    config = build_config(row, microbatch=microbatch, factory=factory,
                          selected_variant="R1-B", ffn_dim=103)
    config["protocol_version"] = CORE_PROTOCOL
    config["experiment"]["design"] = "prespecified-base-and-capacity"
    return config


def prepare_core(output, *, microbatch=1, factory="thesis.training.model:build_r1"):
    """Release the prespecified ×4 comparisons in their own protocol."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("prepare output must be empty; use a new configuration release")
    rows, configs = [], []
    for row in catalog()["runs"]:
        if row["run_id"] not in CORE_RUNS:
            continue
        config = _core_config(row, microbatch, factory)
        name = f"{row['run_id']}.json"
        rows.append(dict(row, requires_selection=False, requires_calibration=False,
                         depends_on=["EX-P01", "EX-P02", "EX-P03"], status="ready",
                         reasons=[], config=name, config_sha256=object_hash(config)))
        configs.append((name, config))
    return _write_release(output, CORE_PROTOCOL, rows, configs)


def validate_formal_config(config):
    """Recheck generated dependencies when training starts, not only on release."""
    if config["protocol_version"] not in (PROTOCOL, CORE_PROTOCOL):
        return
    if config["purpose"] != "formal":
        raise ValueError("released protocol requires purpose=formal")
    from .decisions import load_selection, load_calibration
    row = next((r for r in catalog()["runs"] if r["run_id"] == config["run_id"]), None)
    if row is None:
        raise ValueError("formal run absent from experiment catalog")
    if config["protocol_version"] == CORE_PROTOCOL:
        if row["run_id"] not in CORE_RUNS or config != _core_config(
                row, config["train"]["microbatch"], config["model"]["factory"]):
            raise ValueError("formal configuration differs from prespecified core protocol")
        return
    deps = config["experiment"].get("dependencies", {})
    expected = {name for name, needed in (("selection", row["requires_selection"]),
                                          ("calibration", row["requires_calibration"])) if needed}
    if set(deps) != expected:
        raise ValueError("formal dependency records missing or unexpected")
    for value in deps.values():
        if sha256(value["path"]) != value["sha256"]:
            raise ValueError("formal dependency record changed")
    selected = load_selection(deps["selection"]["path"]) if "selection" in deps else None
    calibrated = load_calibration(deps["calibration"]["path"],
                                 selection=deps["selection"]["path"]) if "calibration" in deps else None
    wanted = build_config(row, microbatch=config["train"]["microbatch"], factory=config["model"]["factory"],
        selected_variant=selected["selected_variant"] if selected else None,
        ffn_dim=calibrated["ffn_dim"] if calibrated else None, dependencies=deps)
    if config != wanted:
        raise ValueError("formal configuration differs from released experiment protocol")
    if selected:
        _compatible_source(config, selected["source_config"])
