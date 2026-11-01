"""Read-only, small-metadata provenance inventory; run by root in repo cwd.

No torch, checkpoint loading, data/model computation, network, writes or jobs.
Absent original evidence is reported explicitly; reconstructed configs are not
silently substituted for original metadata.
"""
import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path.cwd()
M = ROOT / "results/gpt_20261031_m/legacy_audit/summary.json"
WANTED = ("g04", "i05", "k01", "k04", "m02", "t02", "w02")
LIMIT = 512 * 1024


def small_json(path):
    if not path.is_file():
        return {"_missing": str(path)}
    if path.stat().st_size > LIMIT:
        return {"_too_large": str(path), "bytes": path.stat().st_size}
    raw = path.read_bytes()
    try:
        return {"_file": str(path), "_sha256": hashlib.sha256(raw).hexdigest(),
                "data": json.loads(raw)}
    except (ValueError, UnicodeError) as exc:
        return {"_invalid": str(path), "error": str(exc)}


def emit(kind, value):
    print(kind, json.dumps(value, ensure_ascii=True, sort_keys=True))


manifest = small_json(M)
if "data" not in manifest:
    emit("M_MANIFEST", manifest)
    raise SystemExit(2)
emit("M_MANIFEST", {k: v for k, v in manifest.items() if k != "data"})
models = manifest["data"]["models"]
seen_commits = set()
for prefix in WANTED:
    matches = [(n, v) for n, v in models.items() if n.startswith(prefix + "_")]
    if len(matches) != 1:
        emit("AMBIGUOUS_MODEL", {"prefix": prefix, "matches": [x[0] for x in matches]})
        continue
    name, model = matches[0]
    meta = model.get("original_meta", {})
    ckpt = pathlib.Path(meta.get("ckpt", "__missing__"))
    run = ckpt.parent if ckpt.is_absolute() else ROOT / ckpt.parent
    emit("MODEL_CHAIN", {"name": name, "source": model.get("source"),
                         "source_sha256": model.get("source_sha256"),
                         "original_meta": meta, "run_dir": str(run)})
    for filename in ("metrics.json", "provenance.json"):
        wrapped = small_json(run / filename)
        data = wrapped.pop("data", None)
        if data is not None:
            if filename == "metrics.json":
                keys = ("run_id", "git_commit", "config_sha256", "data_split_sha256",
                        "seed", "loss", "train_images", "train_studies", "val_studies",
                        "best_sha256", "init_weights_sha256", "pos_weight")
                wrapped["selected"] = {k: data[k] for k in keys if k in data}
            else:
                keys = ("run_id", "git_commit", "seed", "config", "config_snapshot",
                        "data_split", "cache", "best", "started_at", "finished_at",
                        "test_peek_used", "pos_weight", "label_sha256", "train_labels_sha256")
                wrapped["selected"] = {k: data[k] for k in keys if k in data}
                commit = str(data.get("git_commit", ""))
                if re.fullmatch(r"[0-9a-f]{7,40}", commit):
                    seen_commits.add(commit)
                cfg = data.get("config", {}).get("path")
                if cfg:
                    cp = pathlib.Path(cfg)
                    if not cp.is_absolute():
                        cp = ROOT / cp
                    if cp.is_file() and cp.stat().st_size <= LIMIT:
                        emit("CURRENT_CONFIG_AT_RECORDED_PATH_NOT_ORIGINAL_PROOF",
                             {"path": str(cp), "sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                              "recorded_sha256": data.get("config", {}).get("sha256")})
        emit(filename.upper(), wrapped)
    log = run / "train.log"
    if log.is_file():
        # Read only startup lines; this is diagnostic and rounded weights are
        # explicitly insufficient for reconstructing exact training weights.
        with log.open(encoding="utf8", errors="replace") as stream:
            selected = []
            for i, line in enumerate(stream):
                if i >= 200:
                    break
                if re.search(r"pos_weight|train_images|train_studies|TRAIN|Train:|resampl|max_train|valid_official", line, re.I):
                    selected.append(line.rstrip()[:1000])
        emit("STARTUP_LOG_DIAGNOSTIC_ONLY", {"path": str(log), "lines": selected})
    else:
        emit("STARTUP_LOG_DIAGNOSTIC_ONLY", {"_missing": str(log)})

for commit in sorted(seen_commits):
    cmd = ["git", "-c", "user.name=Codex", "-c", "user.email=codex@openai.com",
           "show", f"{commit}:src/train.py"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode:
        emit("HISTORICAL_SOURCE", {"commit": commit, "error": proc.stderr.strip()[:300]})
        continue
    lines = proc.stdout.splitlines()
    begin = next((i for i, line in enumerate(lines) if line.startswith("def compute_pos_weight(")), None)
    if begin is None:
        emit("HISTORICAL_SOURCE", {"commit": commit, "compute_pos_weight": "MISSING"})
        continue
    end = next((i for i in range(begin + 1, len(lines)) if lines[i].startswith("def ")), min(begin + 40, len(lines)))
    emit("HISTORICAL_SOURCE", {"commit": commit, "src_train_sha256": hashlib.sha256(proc.stdout.encode()).hexdigest(),
                               "compute_pos_weight": "\n".join(lines[begin:end]).strip(),
                               "working_tree_dirty_at_old_run_not_resolved": True})
