#!/usr/bin/env python3
"""Plan, start, inspect and resume the locked same-sentence reconstruction study."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_CONFIG = REPO / "config/same_sentence_study.json"
WORKER = HERE / "same_sentence_stages.py"
POLL = 30  # Local heartbeat interval, independent of Codex.


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    """Publish a complete JSON snapshot, even while status is being read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_version(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args])

    return {"commit": git("rev-parse", "HEAD").decode().strip(),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest()}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sources():
    files = [
        *sorted(HERE.glob("same_sentence*.py")),
        *(HERE / name for name in ("run_protocol.py", "run_expanded.py", "score_protocol.py",
                                   "prepare_protocol_clip.py")),
        *(HERE.parent / name for name in ("perturb_avatar.py", "ga_mesh_utils.py", "audit_tracking.py",
                                          "prepare_common_canvas.py", "export_metrical_tracker_to_ga.py",
                                          "export_smirk_to_ga.py", "diagnose_ga_mesh_overlay.py",
                                          "static_rendering/track_folder_for_ga.py")),
    ]
    return {str(path.relative_to(REPO)): sha(path) for path in files}


def resolve(value):
    return str((REPO / Path(value).expanduser()).resolve())


def find_video(data, subject, sequence, camera):
    matches = sorted((Path(data) / subject / "sequences").glob(f"{sequence}-*/images/cam_{camera}.mp4"))
    if len(matches) != 1:
        raise ValueError(f"Expected one source video for {subject}/{sequence}, found {len(matches)}")
    return str(matches[0].resolve(strict=True))


def mica_reference(run, approved):
    status = read(run / "status.json")
    original = read(run / "plan.json")
    if (status["state"] != "complete" or original["profile"] != "full"
            or original.get("tracker", "mica") != "mica" or sha(run / "plan.json") != status["plan_sha256"]):
        raise ValueError(f"Expected an intact, completed full MICA run at {run}")
    fields = ("subjects", "sentences", "seeds", "camera", "fps", "lag_history", "train_steps", "doses",
              "scene_extent", "raster", "face_lpips_raster", "detector_min_paired_coverage")
    if any(original[key] != approved[key] for key in fields):
        raise ValueError("The reference MICA run uses different experimental settings")
    receipt = read(run / "receipts/aggregate.json")
    summary = run / "results/summary.json"
    if receipt["plan_sha256"] != status["plan_sha256"] or sha(summary) != receipt["artifacts"]["results/summary.json"]:
        raise ValueError("The reference MICA aggregate differs from its completed receipt")
    return dict(run=str(run), plan_sha256=status["plan_sha256"], summary_sha256=sha(summary))


def tracking_images(common):
    canvas = read(common / "common_canvas.json")
    folder = common / "tracking_images"
    expected = {f"{frame['timestep']:05d}_00.png" for frame in canvas["frames"]}
    images = {path.name: path for path in folder.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg")}
    if set(images) != expected:
        raise ValueError(f"SMIRK tracking images do not match the canvas frame IDs: {folder}")
    return {name: sha(path) for name, path in sorted(images.items())}


def image_set_sha256(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def plan(args):
    config = read(args.config)
    approved = read(DEFAULT_CONFIG)
    path_keys = ("ga_root", "metrical_root", "mica_root", "vhap_root", "data_root", "archive", "conda_root")
    protocol_keys = approved.keys() - {*path_keys, "identity_priors"}
    if any(config[key] != approved[key] for key in protocol_keys):
        raise ValueError("Configuration differs from the approved study. Review changes before editing the protocol.")
    for key in path_keys:
        config[key] = resolve(config[key])
    config["identity_priors"] = {key: resolve(value) for key, value in config["identity_priors"].items()}
    archive = Path(config["archive"])
    pairs = list(product(config["sentences"], config["subjects"]))
    config["source_config"] = str(args.config.resolve())
    config["profile"] = args.profile
    config["tracker"] = args.tracker
    if args.tracker == "smirk":
        if args.profile.startswith("archive-") or args.prepared_root:
            raise ValueError("SMIRK uses the completed MICA common canvases and new Gaussian checkpoints")
        config["smirk_root"] = resolve(args.smirk_root)
        config["mica_reference"] = mica_reference(args.mica_run, approved)
        if not (Path(config["smirk_root"]) / "pretrained_models/SMIRK_em1.pt").is_file():
            raise ValueError(f"Missing SMIRK_em1 checkpoint under {config['smirk_root']}")
    if args.fresh and args.profile in ("archive-pilot", "archive-smoke"):
        raise ValueError("Archive profiles require archived checkpoints. Use the full or smoke profile for new fits.")
    config["reuse_archive"] = args.tracker == "mica" and not args.fresh and args.profile != "smoke"
    config["code"] = sources()
    if args.profile == "smoke":
        pairs = [("SEN-01", "017")]
        config.update(seeds=[0], train_steps=2, score_frame_limit=12)
        if args.tracker == "mica":
            config["doses"] = {"lag": config["doses"]["lag"]}
    elif args.profile == "archive-smoke":
        pairs = [("SEN-01", "017")]
        config.update(seeds=[0], doses={"lag": config["doses"]["lag"]}, score_frame_limit=12)
    elif args.profile == "archive-pilot":
        pairs = [("SEN-01", subject) for subject in ("017", "018", "024", "037")]
        config["doses"] = {key: config["doses"][key] for key in ("lower_face", "lag")}
    config["train_arm_families"] = {name: name for name in config["doses"]}
    config["clips"] = []
    for sequence, subject in pairs:
        key = f"{subject}/{sequence}"
        video = find_video(config["data_root"], subject, sequence, config["camera"])
        video_hash = sha(video)
        if args.tracker == "smirk":
            baseline = args.mica_run / "clips" / key / "input_manifest.json"
            receipt = read(args.mica_run / "receipts" / key / "prepare.json")
            if (receipt["plan_sha256"] != config["mica_reference"]["plan_sha256"]
                    or sha(baseline) != receipt["artifacts"][str(baseline.relative_to(args.mica_run))]):
                raise ValueError(f"The completed MICA input manifest changed for {key}")
            original = read(baseline)
            canvas = Path(original["input"]) / "common"
            if original["video_sha256"] != video_hash or not (canvas / "tracking_images").is_dir():
                raise ValueError(f"The shared canvas or source video is unavailable for {key}")
            config["clips"].append(dict(key=key, subject=subject, sequence=sequence, video=video,
                                        video_sha256=video_hash, common_canvas=str(canvas),
                                        tracking_images_sha256=image_set_sha256(tracking_images(canvas)),
                                        mica_manifest_sha256=sha(baseline), prepared=None, model_archive=None))
            continue
        override = args.prepared_root / key if args.prepared_root else None
        if override and override.exists() and not (override / "mica").is_dir():
            raise ValueError(f"Explicit prepared input has no mica export: {override}")
        previous = archive / "inputs" / key
        prepared = override if override and (override / "mica").is_dir() else previous
        use_prepared = (prepared / "mica").is_dir()
        batch = archive / ("batch_024" if subject == "024" else "batch_main")
        model_archive = batch if config["reuse_archive"] and sequence == "SEN-01" and use_prepared and prepared == previous else None
        if model_archive and not (model_archive / "mica" / subject / "models").is_dir():
            model_archive = None
        if args.profile.startswith("archive-") and model_archive is None:
            raise ValueError(f"Expected an archived model and its original input for {key}")
        config["clips"].append(dict(key=key, subject=subject, sequence=sequence, video=video,
                                    video_sha256=video_hash, prepared=str(prepared) if use_prepared else None,
                                    model_archive=str(model_archive) if model_archive else None))
    return config


def tasks(config):
    yield "runtime", "runtime", None, None, None
    smirk = config.get("tracker") == "smirk"
    if smirk:
        # Check all tracks and exports before starting the first expensive fit.
        for clip in config["clips"]:
            key = clip["key"]
            for stage in ("prepare", "lock"):
                yield f"{key}/{stage}", stage, key, None, None
    for clip in config["clips"]:
        key = clip["key"]
        if not smirk:
            for stage in ("prepare", "lock"):
                yield f"{key}/{stage}", stage, key, None, None
        for seed, arm in product(config["seeds"], ["clean", *config["doses"]]):
            yield f"{key}/seed_{seed}/{arm}", "model", key, seed, arm
        for stage in ("landmarks", "metrics", "visuals"):
            yield f"{key}/{stage}", stage, key, None, None
    yield "aggregate", "aggregate", None, None, None


@contextmanager
def lease(path):
    with path.open("a+") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process holds {path}") from error
        yield file.fileno()


def locked(path):
    if not path.exists():
        return False
    try:
        with lease(path):
            return False
    except RuntimeError:
        return True


def display(run):
    path = run / "status.json"
    status = read(path)
    if status["state"] in ("queued", "running") and not locked(run / ".lease"):
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(status["updated_at"])).total_seconds()
        if status["state"] == "running" or elapsed > POLL:
            status["state"] = "interrupted"
            status["message"] = "The runner lease is free. Inspect the last task log before resuming."
    print(json.dumps(status, indent=2))


def supervise(run, resume=False, restart_incomplete=False, prepare_only=False):
    with lease(run / ".lease") as fd, ExitStack() as locks:
        # Workers and their training/matting subprocesses inherit the lease. An orphaned
        # writer therefore still prevents another supervisor from writing this run.
        status_path = run / "status.json"
        status = read(status_path)
        if status["state"] == "complete":
            return
        if not resume and status["state"] != "queued":
            raise RuntimeError("Use resume to continue an existing run.")
        config = read(run / "plan.json")
        if prepare_only and config.get("tracker") != "smirk":
            raise ValueError("--prepare-only is available for SMIRK runs.")
        status.update(state="running", pid=os.getpid(), message=None, updated_at=now())
        write(status_path, status)

        def interrupt(signum, _frame):
            raise InterruptedError(signal.Signals(signum).name)

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        child = None
        try:
            if sha(run / "plan.json") != status["plan_sha256"] or config["code"] != sources():
                raise RuntimeError("The locked plan or implementation changed. Use a new run for code/config changes.")
            gpu_lease = locks.enter_context(lease(REPO / "runs/.same-sentence-gpu.lease"))
            environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1",
                               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                               OPENBLAS_NUM_THREADS="2", STUDY_LEASES=f"{fd},{gpu_lease}")
            bindir = Path(config["conda_root"])
            for index, (task, stage, clip, seed, arm) in enumerate(tasks(config), start=1):
                if prepare_only and stage == "model":
                    status.update(state="prepared", task=None, completed_tasks=index - 1,
                                  message="SMIRK inputs and projection checks are complete. Resume to start avatar training.")
                    return
                if config["code"] != sources():
                    raise RuntimeError("Study code changed during execution.")
                receipt = run / "receipts" / f"{task}.json"
                if receipt.is_file():
                    item = read(receipt)
                    if item["task"] != task or item["plan_sha256"] != status["plan_sha256"]:
                        raise RuntimeError(f"Receipt differs from the locked task: {receipt}")
                    for path, digest in item["artifacts"].items():
                        if sha(run / path) != digest:
                            raise RuntimeError(f"Completed artifact changed: {path}")
                    # Runtime is checked on every invocation before reusing downstream results.
                    if stage != "runtime":
                        continue
                mica_prepare = stage == "prepare" and config.get("tracker", "mica") == "mica"
                env_name = "tracker" if mica_prepare or stage == "landmarks" else "gaussian-avatars"
                interpreter = bindir / "envs" / env_name / "bin/python"
                command = [str(interpreter), "-B", str(WORKER), str(run), stage, task]
                if clip:
                    command.extend(["--clip", clip])
                if seed is not None:
                    command.extend(["--seed", str(seed), "--arm", arm])
                if restart_incomplete:
                    command.append("--restart-incomplete")
                log_dir = run / "logs" / task
                log_dir.mkdir(parents=True, exist_ok=True)
                attempt = len(list(log_dir.glob("attempt-*.log"))) + 1
                log = log_dir / f"attempt-{attempt:03}.log"
                status.update(task=task, task_index=index, completed_tasks=index - 1, log=str(log),
                              updated_at=now(), task_started_at=now(), log_bytes=0, log_updated_at=None)
                write(status_path, status)
                with log.open("x") as stream:
                    stream.write(f"{now()} {json.dumps(command)}\n")
                    stream.flush()
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                             stderr=subprocess.STDOUT, env=environment, cwd=REPO,
                                             start_new_session=True, pass_fds=tuple(sorted({fd, gpu_lease})))
                    while True:
                        try:
                            code = child.wait(timeout=POLL)
                            break
                        except subprocess.TimeoutExpired:
                            status["updated_at"] = now()
                            info = log.stat()
                            status["log_bytes"] = info.st_size
                            status["log_updated_at"] = datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(timespec="seconds")
                            write(status_path, status)
                    if code:
                        raise RuntimeError(f"{task} exited with code {code}. See {log}")
                    child = None
                if not receipt.is_file():
                    raise RuntimeError(f"{task} exited without a completion receipt")
            if not (run / "results/summary.json").is_file():
                raise RuntimeError("Missing final results")
            status.update(state="complete", task=None, completed_tasks=status["total_tasks"],
                          results=str(run / "results"), message=None)
        except (Exception, KeyboardInterrupt) as error:
            status.update(state="interrupted" if isinstance(error, (InterruptedError, KeyboardInterrupt)) else "failed",
                          message=str(error))
            raise
        finally:
            if child is not None and process_group_exists(child.pid):
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            status.update(updated_at=now(), pid=None)
            write(status_path, status)


def process_group_exists(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def launch(run, resume=False, restart=False, prepare_only=False):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "run", str(run)]
    if resume:
        command.append("--resume")
    if restart:
        command.append("--restart-incomplete")
    if prepare_only:
        command.append("--prepare-only")
    with (run / "supervisor.log").open("a") as log:
        worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, cwd=REPO)
    print(f"Started supervisor PID {worker.pid}. Status: {run / 'status.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "start", "status", "resume", "run"):
        command = commands.add_parser(action)
        command.add_argument("directory", type=lambda value: Path(value).resolve())
        if action in ("plan", "start"):
            command.add_argument("--profile", default="full", choices=("full", "smoke", "archive-smoke", "archive-pilot"))
            command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
            command.add_argument("--tracker", choices=("mica", "smirk"), default="mica")
            command.add_argument("--mica-run", type=lambda value: Path(value).resolve(),
                                 default=REPO / "runs/same_sentence_full",
                                 help="Completed full MICA run supplying SMIRK's matched canvases")
            command.add_argument("--smirk-root", default="../other/smirk", help="Local SMIRK checkout")
            command.add_argument("--prepared-root", type=lambda value: Path(value).resolve())
            command.add_argument("--fresh", action="store_true", help="Train new models instead of using archived models")
        if action in ("resume", "run"):
            command.add_argument("--restart-incomplete", action="store_true",
                                 help="Archive the partial fit/preparation and restart that task from its original inputs")
        if action in ("start", "resume"):
            command.add_argument("--foreground", action="store_true")
        if action in ("start", "resume", "run"):
            command.add_argument("--prepare-only", action="store_true",
                                 help="Pause the SMIRK run after track and projection validation")
        if action == "run":
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.directory
    try:
        if args.action in ("plan", "start"):
            if getattr(args, "prepare_only", False) and args.tracker != "smirk":
                parser.error("--prepare-only requires --tracker smirk")
            config = plan(args)
            if args.action == "plan":
                summary = {key: config[key] for key in ("tracker", "profile", "seeds", "train_steps", "reuse_archive", "clips")}
                summary["tasks"] = len(list(tasks(config)))
                print(json.dumps(summary, indent=2))
                return
            run.mkdir(parents=True, exist_ok=False)
            write(run / "plan.json", config)
            write(run / "status.json", dict(state="queued", profile=config["profile"], tracker=config["tracker"], task=None,
                                            completed_tasks=0, total_tasks=len(list(tasks(config))), updated_at=now(),
                                            plan_sha256=sha(run / "plan.json"), pid=None, results=None))
        if args.action == "status":
            display(run)
        elif args.action == "run":
            supervise(run, args.resume, args.restart_incomplete, args.prepare_only)
        else:
            resume = args.action == "resume"
            restart = resume and args.restart_incomplete
            if args.foreground:
                supervise(run, resume, restart, args.prepare_only)
            else:
                launch(run, resume, restart, args.prepare_only)
    except (OSError, RuntimeError, ValueError, InterruptedError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
