"""Single-device FP32 training with explicit, auditable center transactions."""
import copy
import importlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from .common import (append_jsonl, environment, now, object_hash, sha256, state_hash,
                     synchronize, tensor_hash, write_json)
from .config import comparison_hash, resolve_config
from .data import load_manifest, sample_batch, center_references
from .model import create_model, derived_seed, source_manifest
from .scheduler import lr_at, scheduler_state

CHECKPOINT_FORMAT = "r1-training-checkpoint-v1"


def execution_signature(device):
    env = environment(device)
    keys = ("torch", "platform", "cuda_runtime", "threads", "deterministic", "precision",
            "tf32_matmul", "tf32_cudnn", "gpu_name", "gpu_count")
    return {key: env.get(key) for key in keys}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def rng_state():
    np_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[np_state[0], np_state[1].tolist(),
                np_state[2], np_state[3], np_state[4]], torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count changed across resume")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def finite_tensors(values):
    return all(bool(torch.isfinite(v).all()) for v in values if v is not None)


def validate_optimizer(model, optimizer_state, config, step):
    groups = optimizer_state.get("param_groups", [])
    states = optimizer_state.get("state", {})
    parameters = list(model.parameters())
    if len(groups) != 1 or len(groups[0].get("params", [])) != len(parameters):
        raise ValueError("optimizer parameter group layout is incomplete")
    group = groups[0]
    ids = group["params"]
    if len(set(ids)) != len(ids) or set(states) != (set(ids) if step else set()):
        raise ValueError("optimizer per-parameter state is incomplete")
    t = config["train"]
    expected = dict(lr=lr_at(config, step), betas=tuple(t["betas"]), eps=t["eps"],
                    weight_decay=t["weight_decay"], amsgrad=False, maximize=False, foreach=False)
    for key, value in expected.items():
        actual = tuple(group.get(key, ())) if key == "betas" else group.get(key)
        if actual != value:
            raise ValueError(f"optimizer {key} differs from protocol/scheduler")
    for identifier, param in zip(ids, parameters):
        if not step:
            continue
        state = states[identifier]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("optimizer moments are incomplete")
        if not isinstance(state["step"], torch.Tensor) or state["step"].numel() != 1 or float(state["step"]) != step:
            raise ValueError("optimizer step disagrees with successful updates")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if not isinstance(value, torch.Tensor) or value.shape != param.shape or value.dtype != param.dtype or not bool(torch.isfinite(value).all()):
                raise ValueError(f"invalid optimizer {key} tensor")
        if (state["exp_avg_sq"] < 0).any():
            raise ValueError("negative optimizer second moment")


def norm(values):
    # Return primitive double summaries, never overflow FP32 diagnostic squares.
    return math.sqrt(sum(float(v.detach().double().square().sum()) for v in values if v is not None))


def configure_runtime(config, device):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("only CPU or CUDA single-device FP32 is supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select --device cpu for local interface checks")
    t = config["train"]
    if t["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(t["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = t["tf32"]
    torch.backends.cudnn.allow_tf32 = t["tf32"]
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    return device


def load_checkpoint(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    required = {"format", "config", "config_sha256", "manifest_sha256", "source_sha256",
                "model", "model_metadata", "optimizer", "scheduler", "sampler_rng", "rng",
                "successful_updates", "attempted_steps", "samples_presented", "device_type",
                "created_at", "boundary", "shared_init_mapping"}
    required.update({"training_records", "execution_signature"})
    if set(value) != required or value["format"] != CHECKPOINT_FORMAT or value["boundary"] != "committed":
        raise ValueError("incomplete or incompatible training checkpoint")
    config = resolve_config(value["config"])
    if object_hash(config) != value["config_sha256"]:
        raise ValueError("checkpoint configuration checksum differs")
    step = value["successful_updates"]
    if type(step) is not int or not 0 <= step <= config["train"]["total_updates"]:
        raise ValueError("invalid checkpoint update count")
    if value["attempted_steps"] != step or value["samples_presented"] != step*config["train"]["effective_batch"]:
        raise ValueError("checkpoint attempt/sample counters disagree")
    if value["scheduler"] != scheduler_state(config, step):
        raise ValueError("checkpoint scheduler state disagrees with update count")
    expected_commits = step if config["train"]["center_updates"] else 0
    metadata = value["model_metadata"]
    if set(metadata) != {"center_provenance", "initialization_rng", "bootstrap_rng", "last_update_report"}:
        raise ValueError("checkpoint missing center/RNG metadata")
    if metadata["center_provenance"].get("successful_commits") != expected_commits:
        raise ValueError("checkpoint center commit count differs")
    if metadata["center_provenance"].get("source") != "train-reference":
        raise ValueError("training checkpoint does not carry training-only center provenance")
    if not value["training_records"] or any(not row.get("hr_pixel_sha256") or row.get("split") != "train"
                                            for row in value["training_records"]):
        raise ValueError("checkpoint missing training image identities")
    if not finite_tensors(v for v in value["model"].values() if v.is_floating_point()):
        raise ValueError("checkpoint contains nonfinite model state")
    return value


def apply_model_checkpoint(model, checkpoint):
    metadata = checkpoint["model_metadata"]
    provenance = metadata["center_provenance"]
    if set(provenance) != {"source", "bootstrap", "successful_commits"}:
        raise ValueError("incomplete center provenance")
    bootstrap = provenance["bootstrap"]
    required = {"source", "manifest", "seed", "weight_sha256", "reference_inputs", "stages"}
    if not isinstance(bootstrap, dict) or set(bootstrap) != required or bootstrap["source"] != "train-reference":
        raise ValueError("incomplete center bootstrap metadata")
    manifest = bootstrap["manifest"]
    if not isinstance(manifest, dict) or manifest.get("purpose") != "training" or manifest.get("data_manifest_sha256") != checkpoint["manifest_sha256"]:
        raise ValueError("center bootstrap training manifest mismatch")
    if bootstrap["seed"] != derived_seed(checkpoint["config"]["seed"], "bootstrap"):
        raise ValueError("center bootstrap seed mismatch")
    if not isinstance(bootstrap["weight_sha256"], str) or len(bootstrap["weight_sha256"]) != 64:
        raise ValueError("center bootstrap weights fingerprint missing")
    references = bootstrap["reference_inputs"]
    if not isinstance(references, list) or not references:
        raise ValueError("center bootstrap reference inputs missing")
    train_prefixes = [f"{r['dataset_id']}/{r['image_id']}/x{r['scale']}/" for r in checkpoint["training_records"]]
    sample_sizes = {}
    for reference in references:
        if set(reference) != {"sample_id", "shape", "sha256"}:
            raise ValueError("incomplete bootstrap reference identity")
        name, shape = reference["sample_id"], reference["shape"]
        if name in sample_sizes or not any(name.startswith(prefix) for prefix in train_prefixes):
            raise ValueError("bootstrap reference is not a unique training identity")
        if len(shape) != 4 or shape[:2] != [1, 3] or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("invalid bootstrap reference shape")
        if not isinstance(reference["sha256"], str) or len(reference["sha256"]) != 64:
            raise ValueError("bootstrap reference hash missing")
        sample_sizes[name] = shape[2]*shape[3]
    expected_bootstrap_keys = {f"bootstrap:{s}" for s in range(len(model.stages))}
    if set(metadata["bootstrap_rng"]) != expected_bootstrap_keys or set(metadata["initialization_rng"]) != set(model.initialization_rng):
        raise ValueError("incomplete center/initialization RNG state")
    for state in list(metadata["bootstrap_rng"].values()) + list(metadata["initialization_rng"].values()):
        torch.Generator(device="cpu").set_state(state.cpu())
    if len(bootstrap["stages"]) != len(model.stages):
        raise ValueError("incomplete bootstrap stages")
    for index, stage in enumerate(bootstrap["stages"]):
        keys = {"stage", "eligible", "replaced", "retained", "retained_reason", "selected_identities", "derived_seed"}
        if set(stage) != keys or stage["stage"] != index or stage["retained"] != 0 or stage["retained_reason"] is not None:
            raise ValueError("invalid bootstrap stage provenance")
        if stage["replaced"] != model.config.num_centers or stage["eligible"] < stage["replaced"]:
            raise ValueError("incomplete training reference centers")
        identities = stage["selected_identities"]
        if len(identities) != stage["replaced"] or len({tuple(v) for v in identities}) != len(identities):
            raise ValueError("duplicate/missing bootstrap selected identities")
        if any(len(v) != 2 or v[0] not in sample_sizes or type(v[1]) is not int or not 0 <= v[1] < sample_sizes[v[0]] for v in identities):
            raise ValueError("bootstrap token outside training references")
        if stage["derived_seed"] != derived_seed(bootstrap["seed"], f"bootstrap:{index}"):
            raise ValueError("bootstrap stage RNG seed mismatch")
    if checkpoint["shared_init_mapping"] != model.shared_init_mapping:
        raise ValueError("common initialization mapping differs from checkpoint")
    model.load_state_dict(checkpoint["model"], strict=True)
    for name, value in checkpoint["model_metadata"].items():
        setattr(model, name, copy.deepcopy(value))
    model.shared_init_mapping = copy.deepcopy(checkpoint["shared_init_mapping"])
    if model.pending_statistics() is not None:
        raise RuntimeError("restored checkpoint is not a center transaction boundary")
    model.validate_state()


class Trainer:
    def __init__(self, config, manifest, output_dir, device="cpu", data_root=None,
                 resume=None, allow_formal=False):
        self.config = resolve_config(config)
        from .experiments import validate_formal_config
        validate_formal_config(self.config)
        if self.config["purpose"] != "pilot" and not allow_formal:
            raise ValueError("formal candidate requires explicit --allow-formal after protocol review")
        self.device = configure_runtime(self.config, device)
        self.manifest = load_manifest(manifest, data_root=data_root, verify_hashes=True)
        self.train_records = self.manifest.select("train")
        self.val_records = self.manifest.select("val")
        scale = self.config["model"]["scale"]
        self.train_records = [r for r in self.train_records if int(r["scale"]) == scale]
        self.val_records = [r for r in self.val_records if int(r["scale"]) == scale]
        if not self.train_records or not self.val_records:
            raise ValueError("manifest needs separate train AND validation pairs for this scale")
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.session = uuid.uuid4().hex[:12]
        # Retention only owns files newly created by this Trainer session.
        # Never infer ownership by globbing an existing experiment directory.
        self._session_checkpoints = {}
        self.model = create_model(self.config, self.device).train()
        self.sources = source_manifest(self.model)
        self.config_hash = object_hash(self.config)
        self.comparison_hash = comparison_hash(self.config, self.manifest.sha256)
        selection = self.config["experiment"].get("dependencies", {}).get("selection")
        if (self.config["protocol_version"] == "P-3090-source-v1" and self.config["purpose"] == "formal"
                and selection):
            from .decisions import load_selection
            selected = load_selection(selection["path"])
            if self.sources != selected["source_sha256"]:
                raise ValueError("formal model/pipeline source differs from selected R1 experiment")
            if scale == 4 and selected["comparison_protocol_sha256"] != self.comparison_hash:
                raise ValueError("formal x4 data/protocol differs from selected R1 experiment")
        self.generator = torch.Generator(device="cpu").manual_seed(derived_seed(self.config["seed"], "data"))
        t = self.config["train"]
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                          eps=t["eps"], weight_decay=t["weight_decay"], foreach=False)
        self.successful_updates = self.attempted_steps = self.samples_presented = 0
        self.failed = False
        self.run_manifest = self.output / "run_manifest.json"
        if self.run_manifest.exists() and resume is None:
            raise ValueError("output already contains a run; resume explicitly or choose a new output directory")
        if any(self.output.iterdir()) and not self.run_manifest.exists():
            raise ValueError("output directory must be empty or contain a matching resumable run")
        if resume is not None:
            self._restore(resume)
        else:
            self._bootstrap()
        self.attempt_id = self.output.name
        if self.run_manifest.exists():
            prior = json.loads(self.run_manifest.read_text())
            if prior["config_sha256"] != self.config_hash or prior["data_manifest_sha256"] != self.manifest.sha256:
                raise ValueError("existing output belongs to different configuration/data")
            if prior.get("successful_updates", 0) > self.successful_updates:
                raise ValueError("output contains progress newer than checkpoint; resume in a new attempt directory")
            for logfile in ("train_steps.jsonl", "center_updates.jsonl"):
                path = self.output / logfile
                if path.exists():
                    for line in path.read_text().splitlines():
                        row = json.loads(line)
                        if row.get("successful_update", 0) > self.successful_updates or row.get("status") == "failed":
                            raise ValueError("logs extend beyond checkpoint or contain failure; use a new attempt directory")
        write_json(self.output / "resolved_config.json", self.config)
        environment_snapshot = environment(self.device)
        write_json(self.output / "environment.json", environment_snapshot)
        write_json(self.output / "data_manifest.json", dict(sha256=self.manifest.sha256, records=self.manifest.records))
        write_json(self.output / "sessions" / self.session / "environment.json", environment_snapshot)
        write_json(self.output / "sessions" / self.session / "data_manifest.json",
                   dict(sha256=self.manifest.sha256, records=self.manifest.records))
        write_json(self.output / "shared_init_mapping.json", self.model.shared_init_mapping)
        write_json(self.output / "center_bootstrap.json", self.model.center_provenance)
        self._update_manifest("ready", resumed_from=str(Path(resume).resolve()) if resume else None)

    def _bootstrap(self):
        t = self.config["train"]
        refs = center_references(self.train_records, t["bootstrap_count"], t["patch_size"], self.config["model"]["scale"])
        refs = [(name, image.to(self.device)) for name, image in refs]
        self.model.bootstrap_centers(refs, source="train-reference",
            manifest=dict(purpose="training", data_manifest_sha256=self.manifest.sha256,
                          selection="sorted training IDs; central LR crop; no augmentation",
                          patch_size=t["patch_size"], requested_images=t["bootstrap_count"]),
            seed=derived_seed(self.config["seed"], "bootstrap"))
        # Source tag alone cannot establish valid centers for this training run.
        retained = sum(stage["retained"] for stage in self.model.center_provenance["bootstrap"]["stages"])
        if retained:
            raise ValueError(f"bootstrap retained {retained} temporary centers; provide more valid training references")

    def _restore(self, path):
        checkpoint = load_checkpoint(path)
        for key, expected in (("config_sha256", self.config_hash), ("manifest_sha256", self.manifest.sha256),
                              ("source_sha256", self.sources), ("device_type", self.device.type)):
            if checkpoint[key] != expected:
                raise ValueError(f"resume {key} mismatch; do not silently splice different runs")
        if checkpoint["execution_signature"] != execution_signature(self.device):
            raise ValueError("resume runtime/threads/precision environment differs from checkpoint")
        apply_model_checkpoint(self.model, checkpoint)
        validate_optimizer(self.model, checkpoint["optimizer"], self.config, checkpoint["successful_updates"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if not finite_tensors(v for state in self.optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)):
            raise ValueError("nonfinite optimizer checkpoint")
        self.generator.set_state(checkpoint["sampler_rng"].cpu())
        self.successful_updates = checkpoint["successful_updates"]
        self.attempted_steps = checkpoint["attempted_steps"]
        self.samples_presented = checkpoint["samples_presented"]
        restore_rng(checkpoint["rng"])

    def _update_manifest(self, status, **extra):
        prior = json.loads(self.run_manifest.read_text()) if self.run_manifest.exists() else {}
        prior.update(run_id=self.config["run_id"], attempt_id=self.output.name,
                     protocol_version=self.config["protocol_version"], purpose=self.config["purpose"],
                     model_variant=self.config["model"]["variant"], seed=self.config["seed"],
                     scale=self.config["model"]["scale"], config_sha256=self.config_hash,
                     comparison_protocol_sha256=self.comparison_hash,
                     data_manifest_sha256=self.manifest.sha256, source_sha256=self.sources,
                     status=status, successful_updates=self.successful_updates,
                     attempted_steps=self.attempted_steps, session=self.session,
                     updated_at=now(), **extra)
        prior.setdefault("created_at", now())
        write_json(self.run_manifest, prior)

    def checkpoint(self):
        if self.failed or self.attempted_steps != self.successful_updates:
            raise RuntimeError("failed/partial attempt cannot be checkpointed; recover last committed checkpoint")
        if self.model.pending_statistics() is not None:
            raise RuntimeError("cannot save a pending center transaction")
        value = dict(format=CHECKPOINT_FORMAT, config=self.config, config_sha256=self.config_hash,
                     manifest_sha256=self.manifest.sha256, source_sha256=self.sources,
                     model=cpu_tree(self.model.state_dict()),
                     model_metadata={name: cpu_tree(getattr(self.model, name, None)) for name in
                                     ("center_provenance", "initialization_rng", "bootstrap_rng", "last_update_report")},
                     optimizer=cpu_tree(self.optimizer.state_dict()),
                     scheduler=scheduler_state(self.config, self.successful_updates),
                     sampler_rng=self.generator.get_state(), rng=cpu_tree(rng_state()),
                     successful_updates=self.successful_updates, attempted_steps=self.attempted_steps,
                     samples_presented=self.samples_presented, device_type=self.device.type,
                     created_at=now(), boundary="committed", shared_init_mapping=self.model.shared_init_mapping)
        value["training_records"] = [{key: row[key] for key in
                                     ("dataset_id", "image_id", "split", "scale", "hr_sha256", "hr_pixel_sha256")}
                                     for row in self.train_records]
        value["execution_signature"] = execution_signature(self.device)
        path = self.output / "checkpoints" / f"step_{self.successful_updates:08d}.pt"
        path.parent.mkdir(exist_ok=True)
        newly_created = not path.exists()
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temp = Path(stream.name)
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        digest = sha256(path)
        if newly_created:
            self._session_checkpoints[path] = dict(step=self.successful_updates, sha256=digest,
                                                   validated=False)
        elif path in self._session_checkpoints:
            # Rewriting a checkpoint changes its identity and invalidates any
            # prior successful-validation marker for retention purposes.
            self._session_checkpoints[path].update(sha256=digest, validated=False)
        write_json(self.output / "latest_checkpoint.json", dict(path=str(path.resolve()), sha256=digest,
                                                               successful_update=self.successful_updates))
        return path

    def _retain_checkpoints(self, checkpoint):
        """Prune only owned, successfully validated, superseded nonanchors.

        A validation CSV retains the checkpoint SHA even after its weights are
        retired. Durable save_every anchors, step zero and the latest complete
        recovery point remain on disk. Files from earlier sessions or direct
        nonvalidation saves are never candidates for this cleanup.
        """
        checkpoint = Path(checkpoint)
        t = self.config["train"]
        if t.get("checkpoint_retention", "all") != "anchors_and_latest":
            return
        latest = json.loads((self.output / "latest_checkpoint.json").read_text())
        if (Path(latest["path"]).resolve() != checkpoint.resolve()
                or latest["successful_update"] != self.successful_updates
                or sha256(checkpoint) != latest["sha256"]):
            raise ValueError("retention latest checkpoint index differs from validated state")
        if checkpoint in self._session_checkpoints:
            self._session_checkpoints[checkpoint]["validated"] = True
        for path, record in list(self._session_checkpoints.items()):
            step = record["step"]
            if (path == checkpoint or not record["validated"] or step == 0
                    or step % t["save_every"] == 0 or step == t["total_updates"]):
                continue
            if step >= self.successful_updates:
                continue
            # Refuse to remove files modified outside this session, even when
            # their names match an owned checkpoint.
            if not path.is_file() or path.is_symlink() or sha256(path) != record["sha256"]:
                continue
            evaluation = self.output / "evaluations" / "val" / f"step_{step:08d}" / "evaluation.json"
            report = json.loads(evaluation.read_text()) if evaluation.is_file() else {}
            if (report.get("status") != "complete" or report.get("failed_count") != 0
                    or not report.get("state_isolation_verified")
                    or report.get("identity", {}).get("checkpoint_sha256") != record["sha256"]):
                continue
            entry = dict(session=self.session, policy="anchors_and_latest", successful_update=step,
                         checkpoint=str(path.resolve()), checkpoint_sha256=record["sha256"],
                         evaluation=str(evaluation.resolve()), replacement=str(checkpoint.resolve()),
                         replacement_sha256=latest["sha256"], timestamp=now())
            # Write intent before removal so an interruption cannot silently
            # erase checkpoint identity without leaving an audit record.
            append_jsonl(self.output / "checkpoint_retention.jsonl", dict(entry, status="retire_intent"))
            path.unlink()
            append_jsonl(self.output / "checkpoint_retention.jsonl", dict(entry, status="retired"))
            del self._session_checkpoints[path]

    def identity(self, checkpoint):
        return dict(run_id=self.config["run_id"], attempt_id=self.attempt_id,
                    protocol_version=self.config["protocol_version"], purpose=self.config["purpose"],
                    model_variant=self.config["model"]["variant"], seed=self.config["seed"],
                    scale=self.config["model"]["scale"], config_sha256=self.config_hash,
                    comparison_protocol_sha256=self.comparison_hash,
                    data_manifest_sha256=self.manifest.sha256, dataset_manifest_sha256=self.manifest.sha256,
                    model_configuration_sha256=object_hash(self.config["model"]),
                    checkpoint_sha256=sha256(checkpoint), successful_update=self.successful_updates,
                    source_type="project_training", device=str(self.device),
                    environment_sha256=sha256(self.output / "environment.json"))

    def validate(self, checkpoint):
        from .evaluation import evaluate
        output = self.output / "evaluations" / "val" / f"step_{self.successful_updates:08d}"
        if (output / "evaluation.json").exists():
            prior = json.loads((output / "evaluation.json").read_text())
            if prior.get("identity", {}).get("checkpoint_sha256") == sha256(checkpoint):
                if prior.get("status") != "complete" or prior.get("failed_count") != 0 or not prior.get("state_isolation_verified"):
                    raise RuntimeError("cached validation is incomplete/invalid; use a new attempt after resolving failures")
                return prior
            raise ValueError("validation already exists for a different checkpoint")
        before = state_hash(self.model)
        identity = self.identity(checkpoint)
        identity["split"] = "val"
        report = evaluate(self.model, self.val_records, output, identity, self.device, save_images=False)
        if state_hash(self.model) != before or self.model.pending_statistics() is not None:
            raise RuntimeError("evaluation mutated model/center state")
        if report["failed_count"]:
            raise RuntimeError("validation incomplete; see per-image failures, do not omit failed images")
        return report

    def step(self):
        if self.failed:
            raise RuntimeError("failed attempt cannot continue in memory; recover last committed checkpoint")
        if self.successful_updates >= self.config["train"]["total_updates"]:
            raise RuntimeError("configured training budget already complete")
        self.model.train()
        t = self.config["train"]
        self.attempted_steps += 1
        step = self.successful_updates + 1
        lr = lr_at(self.config, self.successful_updates)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        diagnostics = step == 1 or step % t["diagnostics_every"] == 0
        before = [p.detach().clone() for p in self.model.parameters()] if diagnostics else None
        center_before = tensor_hash(self.model.centers) if diagnostics else None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        synchronize(self.device)
        start = time.perf_counter()
        total_loss = 0.0
        metadata = []
        row = dict(run_id=self.config["run_id"], attempt_id=self.attempt_id, session=self.session,
                   protocol_version=self.config["protocol_version"], model_variant=self.config["model"]["variant"],
                   seed=self.config["seed"], attempted_step=self.attempted_steps,
                   successful_update=self.successful_updates, lr=lr, loss_name="rgb_l1_mean",
                   microbatch_size=t["microbatch"], effective_batch=t["effective_batch"],
                   accumulation_steps=math.ceil(t["effective_batch"]/t["microbatch"]),
                   optimizer_step_applied=False, center_commit_applied=False, scheduler_advanced=False,
                   profiling_window=not diagnostics, timestamp=now())
        try:
            # Sample the whole effective batch first so microbatch size never
            # changes the data RNG stream or augmentation order.
            lr_images, hr_images, metadata = sample_batch(self.train_records, t["effective_batch"],
                t["patch_size"], self.config["model"]["scale"], self.generator, augment=t["augment"])
            self.samples_presented += t["effective_batch"]
            if t["center_updates"]:
                self.model.begin_update(f"update-{step}")
            for index, offset in enumerate(range(0, t["effective_batch"], t["microbatch"])):
                end = min(offset+t["microbatch"], t["effective_batch"])
                x, target = lr_images[offset:end].to(self.device), hr_images[offset:end].to(self.device)
                kwargs = {"collect_event": f"micro-{index}"} if t["center_updates"] else {}
                prediction = self.model(x, **kwargs)
                if prediction.shape != target.shape or not bool(torch.isfinite(prediction).all()):
                    raise FloatingPointError("nonfinite or mismatched prediction")
                loss = F.l1_loss(prediction, target, reduction="mean")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite loss")
                weight = (end-offset)/t["effective_batch"]
                (loss*weight).backward()
                total_loss += float(loss.detach())*weight
            grads = [p.grad for p in self.model.parameters()]
            if any(g is None for g in grads) or not finite_tensors(grads):
                raise FloatingPointError("missing or nonfinite parameter gradients")
            gradient_norm = norm(grads) if diagnostics else None
            branch_norms = gate_values = fusion_values = None
            if diagnostics:
                named = list(self.model.named_parameters())
                groups = {
                    "coarse": [p.grad for name, p in named if name.startswith("coarse.")],
                    "gate_logit": [p.grad for name, p in named if name.endswith("gate_logit")],
                    "fusion_logits": [p.grad for name, p in named if name.startswith("fusion_logits.")],
                    "ffn": [p.grad for name, p in named if any(part in ("ffn1", "ffn2") for part in name.split("."))],
                }
                branch_norms = {name: norm(values) if values else None for name, values in groups.items()}
                gate_values = {name: float(p.detach().sigmoid()) for name, p in named if name.endswith("gate_logit")}
                fusion_values = {name: float(p.detach().sigmoid()) for name, p in named if name.startswith("fusion_logits.")}
            self.optimizer.step()
            row["optimizer_step_applied"] = True
            if not finite_tensors(self.model.parameters()) or not finite_tensors(
                    v for state in self.optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)):
                raise FloatingPointError("nonfinite optimizer/model state after update; recover from last committed checkpoint")
            center_report = (self.model.finish_update(success=True, backward_complete=True)
                             if t["center_updates"] else {"status": "frozen"})
            row["center_commit_applied"] = t["center_updates"]
            self.successful_updates += 1
            for group in self.optimizer.param_groups:
                group["lr"] = lr_at(self.config, self.successful_updates)
            row["scheduler_advanced"] = True
            synchronize(self.device)
            duration = time.perf_counter()-start
            update_norm = norm(p.detach()-old for p, old in zip(self.model.parameters(), before)) if diagnostics else None
            row.update(status="completed", successful_update=self.successful_updates,
                       samples_presented=self.samples_presented, loss=total_loss, finite_output=True,
                       finite_grad=True, finite_parameters=True, grad_norm_l2=gradient_norm,
                       branch_gradient_norms_l2=branch_norms,
                       gate_sigmoids=gate_values, fusion_sigmoids=fusion_values,
                       branch_diagnostics_timing="before_optimizer_update" if diagnostics else None,
                       update_norm_l2=update_norm, duration_wall_s=duration,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else None,
                       samples=metadata, diagnostic_reason=None if diagnostics else "not_collected_in_timing_window",
                       next_lr=lr_at(self.config, self.successful_updates))
            append_jsonl(self.output / "train_steps.jsonl", row)
            append_jsonl(self.output / "center_updates.jsonl", dict(successful_update=self.successful_updates,
                session=self.session, status=center_report["status"], center_updates=t["center_updates"],
                report=center_report if diagnostics else {"events": center_report.get("events")},
                centers_before_sha256=center_before,
                centers_after_sha256=tensor_hash(self.model.centers) if diagnostics else None,
                successful_commits=self.model.center_provenance["successful_commits"]))
            return row
        except Exception as error:
            self.failed = True
            self.model.abort_update()
            self.optimizer.zero_grad(set_to_none=True)
            row.update(status="failed", samples_presented=self.samples_presented, samples=metadata,
                       duration_wall_s=time.perf_counter()-start,
                       error=f"{type(error).__name__}: {error}")
            append_jsonl(self.output / "train_steps.jsonl", row)
            append_jsonl(self.output / "failures.jsonl", row)
            self._update_manifest("failed", error=row["error"])
            raise

    def run(self, stop_after=None):
        total = self.config["train"]["total_updates"]
        target = total if stop_after is None else stop_after
        if type(target) is not int or not self.successful_updates <= target <= total:
            raise ValueError("stop_after must be an absolute update count within the configured budget")
        self._update_manifest("running")
        try:
            latest_file = self.output / "latest_checkpoint.json"
            if latest_file.exists():
                latest = json.loads(latest_file.read_text())
                checkpoint = Path(latest["path"])
                if latest["successful_update"] != self.successful_updates or sha256(checkpoint) != latest["sha256"]:
                    raise ValueError("latest checkpoint index does not match resumed state")
            else:
                checkpoint = self.checkpoint()
            # Resume never changes the learning-rate horizon; stop_after pauses it.
            self.validate(checkpoint)
            self._retain_checkpoints(checkpoint)
            while self.successful_updates < target:
                row = self.step()
                step = self.successful_updates
                t = self.config["train"]
                if step % t["save_every"] == 0 or step % t["validate_every"] == 0 or step == target:
                    checkpoint = self.checkpoint()
                    self._update_manifest("running", latest_checkpoint=str(checkpoint.resolve()),
                                          checkpoint_sha256=sha256(checkpoint))
                if step % t["validate_every"] == 0 or step == target:
                    self.validate(checkpoint)
                    self._retain_checkpoints(checkpoint)
                if step == 1 or step % t["diagnostics_every"] == 0 or step == target:
                    print(f"{self.config['run_id']} step={step}/{total} loss={row['loss']:.7g} lr={row['lr']:.3g}", flush=True)
            self._update_manifest("completed" if target == total else "paused",
                                  latest_checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint))
            return dict(status="completed" if target == total else "paused", successful_updates=self.successful_updates,
                        checkpoint=str(checkpoint.resolve()))
        except Exception as error:
            self.failed = True
            self._update_manifest("failed", error=f"{type(error).__name__}: {error}")
            raise


def evaluation_model(checkpoint_path, device="cpu"):
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    configure_runtime(config, device)
    model = create_model(config, device)
    if source_manifest(model) != checkpoint["source_sha256"]:
        raise ValueError("evaluation model/pipeline source differs from checkpoint")
    apply_model_checkpoint(model, checkpoint)
    return model.eval(), checkpoint
