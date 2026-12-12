#!/usr/bin/env python3
"""Execute one receipt-producing task for the same-sentence study."""

import argparse
import ast
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from same_sentence import HERE, git_version, image_set_sha256, read, sha, tracking_images, write
from run_protocol import (
    RASTER, START, checkpoint_path, item_key, load_clip, load_flame, load_renderer,
    new_dataset, record_projection, region_bounds, render_conditions, state_from_export,
)
from perturb_avatar import export_training_dataset, lower_face_direction, perturb, read_state
import score_protocol
from same_sentence_report import aggregate, validated_renders, visuals


def command(args, cwd=None, extra_env=None):
    args = list(map(str, args))
    print(repr(args), flush=True)
    fds = tuple(sorted(set(map(int, os.environ.get("STUDY_LEASES", "").split(","))))) if os.environ.get("STUDY_LEASES") else ()
    subprocess.run(args, cwd=cwd, env=dict(os.environ, **(extra_env or {})), check=True, pass_fds=fds)


def python(config, env):
    return Path(config["conda_root"]) / "envs" / env / "bin/python"


def retire(path, args):
    if not path.exists():
        return
    if not args.restart_incomplete:
        raise RuntimeError(f"Partial output at {path}. Inspect its log and use resume --restart-incomplete to start that task over.")
    attempt = 1
    while (archived := path.with_name(f"{path.name}.partial-{attempt:03}")).exists():
        attempt += 1
    path.rename(archived)
    print(f"Preserved incomplete attempt at {archived}", flush=True)


def input_dir(clip, root):
    return Path(clip["prepared"]) if clip["prepared"] else root / "prepared"


def input_hashes(directory, splits):
    files = [directory / "canonical_flame_param.npz", directory / "common_canvas.json",
             *(directory / f"transforms_{split}.json" for split in splits)]
    for rows in splits.values():
        for frame, rgb, mesh, _, _ in rows:
            files.extend((rgb, mesh, directory / frame["fg_mask_path"]))
    return {str(path): sha(path) for path in dict.fromkeys(files)}


def prepare(config, clip, root, args):
    video = Path(clip["video"])
    if sha(video) != clip["video_sha256"]:
        raise ValueError(f"The planned source video changed: {video}")
    if config.get("tracker") == "smirk":
        return prepare_smirk(config, clip, root)
    target = input_dir(clip, root)
    if not clip["prepared"]:
        mica_root, metrical_root, vhap = (Path(config[name]) for name in ("mica_root", "metrical_root", "vhap_root"))
        raw = root / "raw"
        retire(raw, args)
        retire(target, args)
        actor = raw / "actor"
        actor.mkdir(parents=True)
        (actor / "video.mp4").symlink_to(video)
        prior = config["identity_priors"].get(clip["subject"])
        if prior:
            prior = Path(prior)
        else:
            # Use the first frame of the subject's SEN-01, as in the existing MICA recipe.
            prior_dir = args.run / "identities" / clip["subject"]
            prior = subject_prior(config, clip["subject"], prior_dir, mica_root)
        shutil.copyfile(prior, actor / "identity.npy")
        tracker_config = raw / "matched_mica.yml"
        tracker_config.write_text(
            f"actor: {str(actor)!r}\nsave_folder: {str(raw / 'track') + '/'!r}\n"
            "optimize_shape: true\noptimize_jaw: true\nbegin_frames: 1\n"
            "keyframes: [0, 1]\nfps: 25\nbbox_scale: 3.5\n"
        )
        command([sys.executable, metrical_root / "tracker.py", "--cfg", tracker_config], cwd=metrical_root)
        prefit_video = raw / "prefit.mp4"
        prefit_video.symlink_to(video)
        # Require the local November model cache so a remote update cannot silently change mattes.
        import torch
        hub = Path(torch.hub.get_dir())
        if not (hub / "PeterL1n_RobustVideoMatting_master/hubconf.py").is_file() or not (
                hub / "checkpoints/rvm_resnet50.pth").is_file():
            raise FileNotFoundError("Missing cached RobustVideoMatting source or ResNet50 weights")
        command([python(config, "VHAP"), vhap / "vhap/preprocess_video.py", "--input", prefit_video,
                 "--target-fps", 25, "--matting-method", "robust_video_matting", "--rvm-downsample-ratio", .125],
                cwd=vhap)
        raw_track = raw / "track/matched_mica"
        # Native cropped RGB/masks are not used by the common-canvas scorer or trainer.
        command([sys.executable, HERE / "prepare_protocol_clip.py", "--output", target, "--video", video,
                 "--actor", actor, "--metrical-track", raw_track, "--crop-alpha", raw / "unused_crop_alpha",
                 "--flame-pkl", Path(config["ga_root"]) / "flame_model/assets/flame/generic_model.pkl",
                 "--prefit", raw / "prefit", "--prefit-video", prefit_video, "--begin-frames", 1,
                 "--source", f"NeRSemble/{clip['key']}/cam_{config['camera']}.mp4",
                 "--camera-id", config["camera"]])
    lineage = target / "lineage.json"
    if read(lineage)["source_video_sha256"] != clip["video_sha256"]:
        raise ValueError(f"Export/video provenance differs for {target}")
    splits, rows = load_clip(target / "mica")
    output = root / "input_manifest.json"
    write(output, dict(video=str(video), video_sha256=clip["video_sha256"], input=str(target),
                       lineage_sha256=sha(lineage), archived=bool(clip["prepared"]),
                       identity_sha256=sha(root / "raw/actor/identity.npy") if not clip["prepared"] else None,
                       frame_count=len(rows), files=input_hashes(target / "mica", splits)))
    return [output]


def prepare_smirk(config, clip, root):
    source = Path(config["mica_reference"]["run"]) / "clips" / clip["key"] / "input_manifest.json"
    if sha(source) != clip["mica_manifest_sha256"]:
        raise ValueError(f"The MICA input manifest changed: {source}")
    original = read(source)
    common = Path(clip["common_canvas"])
    core = read(common / "common_canvas.json")
    mica = Path(original["input"]) / "mica"
    recorded = mica / "common_canvas.json"
    if sha(recorded) != original["files"][str(recorded)]:
        raise ValueError(f"The MICA canvas provenance changed: {recorded}")
    provenance = read(recorded)
    if (any(provenance.get(key) != value for key, value in core.items())
            or (core["camera_id"], core["fps"], core["canvas_size"]) != (config["camera"], config["fps"], 512)):
        raise ValueError(f"Common canvas differs from the completed MICA run for {clip['key']}")
    tracking = common / "tracking_images"
    tracking_hashes = tracking_images(common)
    if image_set_sha256(tracking_hashes) != clip["tracking_images_sha256"]:
        raise ValueError(f"SMIRK tracker pixels changed after planning for {clip['key']}")
    target = root / "prepared"
    smirk = Path(config["smirk_root"])
    ga = Path(config["ga_root"])

    def check_pixels(base):
        mica_splits, _ = load_clip(mica)
        smirk_splits, rows = load_clip(base)
        for split, entries in smirk_splits.items():
            old_entries = mica_splits[split]
            if [item[3:] for item in entries] != [item[3:] for item in old_entries]:
                raise ValueError(f"SMIRK frame/camera membership differs in {clip['key']}/{split}")
            for (frame, image, _, _, _), (old, old_image, _, _, _) in zip(entries, old_entries):
                for actual, previous in ((image, old_image), (base / frame["fg_mask_path"], mica / old["fg_mask_path"])):
                    if sha(actual) != original["files"][str(previous)]:
                        raise ValueError(f"SMIRK RGB or alpha differs from the locked MICA pixels: {actual}")
        return smirk_splits, rows

    if not target.exists():
        with new_dataset(target) as stage:
            params = stage / "smirk_tracks.pt"
            script = HERE.parent / "static_rendering/track_folder_for_ga.py"
            command([python(config, "smirk"), "-B", script, "--image-dir", tracking,
                     "--checkpoint", smirk / "pretrained_models/SMIRK_em1.pt", "--preserve-frame-shape",
                     "--device", "cpu", "--output", params], cwd=smirk,
                    extra_env={"PYTHONPATH": str(smirk), "HF_HUB_OFFLINE": "1", "MKL_NUM_THREADS": "2"})
            base = stage / "smirk"
            command([sys.executable, "-B", HERE.parent / "export_smirk_to_ga.py", "--track-params", params,
                     "--common-canvas", common, "--target", base])
            shutil.copyfile(common / "common_canvas.json", base / "common_canvas.json")
            check_pixels(base)
            diagnostics = stage / "projection_qa"
            try:
                command([sys.executable, "-B", HERE.parent / "diagnose_ga_mesh_overlay.py", "--dataset", base,
                         "--ga-root", ga, "--track-params", params, "--frames", "all", "--out_dir", diagnostics])
            except subprocess.CalledProcessError:
                if diagnostics.is_dir():
                    attempt = Path(tempfile.mkdtemp(prefix="projection_failed-", dir=root))
                    diagnostics.rename(attempt / "projection_qa")
                    print(f"Saved failed SMIRK projection diagnostics at {attempt}", flush=True)
                raise
            export_meta = base / "smirk_export.json"
            write(export_meta, {**read(export_meta), "track_params": str(target / params.name)})
            write(stage / "tracking_inputs.json", tracking_hashes)
    if read(target / "tracking_inputs.json") != tracking_hashes:
        raise ValueError(f"The SMIRK tracker RGB changed after fitting: {tracking}")
    base = target / "smirk"
    splits, rows = check_pixels(base)
    projection = target / "projection_qa/mesh_upright_report.json"
    report = read(projection)
    if (len(report) != len(rows) or any(item["status"] != "UPRIGHT" or not item["reference_pass"] for item in report)):
        raise ValueError(f"Incomplete or failed SMIRK projection audit: {projection}")
    output = root / "input_manifest.json"
    write(output, dict(video=clip["video"], video_sha256=clip["video_sha256"], input=str(target),
                       common_canvas=str(common), mica_manifest_sha256=clip["mica_manifest_sha256"],
                       frame_count=len(rows), files=input_hashes(base, splits),
                       projection=dict(frames=len(report),
                                       max_frame_mean_error_px=max(item["native_reference_mean_error_px"] for item in report),
                                       report_sha256=sha(projection))))
    return [output, projection, target / "tracking_inputs.json", target / "smirk_tracks.pt", base / "smirk_export.json"]


def subject_prior(config, subject, output, mica_root):
    sen01 = next(clip for clip in config["clips"] if clip["subject"] == subject and clip["sequence"] == "SEN-01")
    video = Path(sen01["video"])
    if sha(video) != sen01["video_sha256"]:
        raise ValueError(f"Identity source changed: {video}")
    if not output.exists():
        with new_dataset(output) as stage:
            (stage / "images").mkdir()
            command(["ffmpeg", "-v", "error", "-i", video, "-frames:v", 1, "-update", 1,
                     stage / "images/identity.png"])
            command([sys.executable, mica_root / "demo.py", "-i", stage / "images",
                     "-a", stage / "arcface", "-o", stage / "output",
                     "-m", mica_root / "data/pretrained/mica.tar"], cwd=mica_root)
            candidates = list((stage / "output").rglob("identity.npy"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one MICA identity for {subject}, found {len(candidates)}")
            shutil.copyfile(candidates[0], stage / "identity.npy")
            write(stage / "manifest.json", dict(video_sha256=sen01["video_sha256"],
                                                 identity_sha256=sha(stage / "identity.npy")))
    prior = output / "identity.npy"
    if read(output / "manifest.json") != dict(video_sha256=sen01["video_sha256"], identity_sha256=sha(prior)):
        raise ValueError(f"Previously generated identity differs from its manifest: {prior}")
    return prior


def runtime(config, run):
    import torch
    import torchvision
    import diff_gaussian_rasterization._C as rasterizer
    import simple_knn._C as knn

    if not torch.cuda.is_available():
        raise RuntimeError("GaussianAvatars requires CUDA. Run this on the GPU workstation with the pinned environments.")
    device = torch.cuda.get_device_properties(0)
    ga = Path(config["ga_root"])
    assets = [Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth",
              ga / "flame_model/assets/flame/generic_model.pkl", ga / "flame_model/assets/flame/FLAME_masks.pkl",
              Path(rasterizer.__file__), Path(knn.__file__)]
    repositories = {"ga": git_version(ga), "rasterizer": git_version(ga / "submodules/diff-gaussian-rasterization"),
                    "knn": git_version(ga / "submodules/simple-knn")}
    if config.get("tracker") == "smirk":
        smirk = Path(config["smirk_root"])
        repositories["smirk"] = git_version(smirk)
        assets.extend([smirk / "pretrained_models/SMIRK_em1.pt", smirk / "assets/face_landmarker.task"])
        packages = ("torch", "torchvision", "timm", "mediapipe", "opencv-python", "scikit-image", "numpy")
        code = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in " + repr(packages) + "}))"
        smirk_packages = json.loads(subprocess.check_output([python(config, "smirk"), "-B", "-c", code]))
    else:
        smirk_packages = None
    if config.get("tracker", "mica") == "mica" and any(not clip["prepared"] for clip in config["clips"]):
        repositories.update({key: git_version(config[key]) for key in ("mica_root", "metrical_root", "vhap_root")})
        assets.extend([Path(config["mica_root"]) / "data/pretrained/mica.tar",
                       Path(torch.hub.get_dir()) / "checkpoints/rvm_resnet50.pth",
                       *(Path(p) for p in config["identity_priors"].values())])
        hub_source = Path(torch.hub.get_dir()) / "PeterL1n_RobustVideoMatting_master"
        if not (hub_source / "hubconf.py").is_file():
            raise FileNotFoundError(f"Missing pinned local matting source: {hub_source}")
        assets.extend(sorted(hub_source.rglob("*.py")))
        retinaface = sorted((Path.home() / ".insightface/models/antelopev2").glob("*.onnx"))
        if not retinaface:
            raise FileNotFoundError("Missing the local MICA RetinaFace model cache (antelopev2)")
        assets.extend(retinaface)
    for env, packages in (
        ("gaussian-avatars", ("torch", "torchvision", "scipy", "numpy", "Pillow", "lpips")),
        ("tracker", ("torch", "mediapipe", "opencv-python", "numpy", "Pillow")),
    ):
        if env == "gaussian-avatars":
            ga_packages = {name: importlib.metadata.version(name) for name in packages}
        else:
            code = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in " + repr(packages) + "}))"
            tracker_packages = json.loads(subprocess.check_output([python(config, env), "-B", "-c", code]))
    fingerprint = dict(
        gpu=dict(name=device.name, capability=[device.major, device.minor], memory=device.total_memory,
                 driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                text=True).strip().splitlines()),
        torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
        ga_packages=ga_packages, tracker_packages=tracker_packages,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        assets={str(p): sha(p) for p in assets}, repositories=repositories,
    )
    if smirk_packages is not None:
        fingerprint["smirk_packages"] = smirk_packages
    output = run / "runtime.json"
    if output.is_file() and read(output) != fingerprint:
        raise RuntimeError("Runtime, GA sources or pinned assets differ from the original run.")
    if not output.exists():
        write(output, fingerprint)
    return [output]


def lock(config, clip, root):
    import torch
    from PIL import Image

    ga = Path(config["ga_root"])
    tracker = config.get("tracker", "mica")
    directory = input_dir(clip, root) / tracker
    splits, all_rows = load_clip(directory)
    manifest = read(root / "input_manifest.json")
    if input_hashes(directory, splits) != manifest["files"]:
        raise ValueError(f"Prepared clip inputs changed since ingest: {directory}")
    matrices = [row[2]["transform_matrix"] for row in all_rows]
    np.testing.assert_allclose(matrices, np.broadcast_to(matrices[0], np.shape(matrices)),
                               atol=1e-8, rtol=0, err_msg="Expected fixed camera extrinsics")
    if config["lag_history"] != START or config["raster"] != RASTER:
        raise ValueError("Locked protocol differs from the historical frame/raster recipe")
    rows = [row for row in all_rows if row[0] == "train" and row[2]["timestep_index"] >= START]
    trained_frames = [row[-1] for row in rows]
    if config.get("score_frame_limit"):
        rows = rows[:config["score_frame_limit"]]
    if not rows:
        raise ValueError(f"No eligible training timestamps for {clip['key']}")
    flame = load_flame(ga, torch.device("cpu"))
    clean = state_from_export(flame, splits)
    direction, support = lower_face_direction(flame, clean, 35)
    variants = {"clean": clean}
    for family, doses in config["doses"].items():
        for grade, dose in zip(("low", "high"), doses):
            values = SimpleNamespace(family=family, component=0, fps=config["fps"])
            variants[f"{family}_{grade}"] = perturb(flame, clean, values, dose, direction)
    if "lag" in config["doses"]:
        from scipy.spatial.transform import Rotation
        for grade, shift in (("low", 1), ("high", 2)):
            lag = variants[f"lag_{grade}"]
            np.testing.assert_allclose(lag["expr"][START:], clean["expr"][START-shift:-shift], atol=1e-6)
            actual = Rotation.from_rotvec(lag["jaw_pose"][START:])
            expected = Rotation.from_rotvec(clean["jaw_pose"][START-shift:-shift])
            if np.max((expected.inv() * actual).magnitude()) > 1e-6:
                raise ValueError(f"Incorrect lag in jaw data for {clip['key']}")
            for key in ("shape", "rotation", "neck_pose", "eyes_pose", "static_offset", "dynamic_offset"):
                np.testing.assert_array_equal(lag[key], clean[key])

    assay = root / "assay"
    if assay.exists():
        # The lock output is promoted atomically. A crash following promotion can use it.
        origin = read(assay / "protocol.json")
        if origin["input_manifest_sha256"] != sha(root / "input_manifest.json"):
            raise ValueError("The existing clip lock is from a different input manifest")
        return [assay / "protocol.json"]
    subject, sequence = clip["subject"], clip["sequence"]
    arms = ["clean", *config["doses"]]
    with new_dataset(assay) as stage:
        base = stage / tracker / subject / sequence
        base.mkdir(parents=True)
        reference = stage / "reference" / subject / sequence
        reference.mkdir(parents=True)
        train_inputs = base / "train_inputs"
        train_inputs.mkdir()
        transforms = {split: read(directory / f"transforms_{split}.json") for split in splits}
        for arm in arms:
            state = variants[arm if arm == "clean" else f"{arm}_high"]
            export_training_dataset(directory, splits, transforms, state, START, train_inputs / arm)
        from same_sentence_report import geometry
        vertices, landmarks = geometry(base, variants, flame, rows, support)
        projection = record_projection(directory, rows, vertices, landmarks)
        records = []
        for row, verts in zip(rows, vertices):
            _, index, frame, image, _, source = row
            name = f"{source:06d}.png"
            path = reference / name
            with Image.open(image) as rgb:
                rgb.convert("RGB").resize((RASTER, RASTER)).save(path)
            with Image.open(directory / frame["fg_mask_path"]) as alpha:
                alpha.convert("L").resize((RASTER, RASTER)).save(reference / f"{source:06d}_alpha.png")
            records.append({**item_key(row), "record_index": index, "filename": name,
                            "reference_sha256": sha(path), "alpha_sha256": sha(reference / f"{source:06d}_alpha.png"),
                            "chin_box": region_bounds(verts[support], frame, RASTER, RASTER, source)})
        write(base / "frames.json", records)
        if tracker == "smirk":
            check_mica_references(config, clip, records)
            projection["native_weak_perspective_audit"] = manifest["projection"]
            projection["smirk_common_focal_px"] = all_rows[0][2]["fl_x"]
        case = dict(subject=subject, tracker=tracker, seeds=config["seeds"], arms=arms,
                    clips=[dict(sequence=sequence, dataset=str(directory), projection=projection,
                                frame_count=len(rows), trained_source_frames=trained_frames)])
        artifacts = [base / "frames.json", base / "geometry.csv", *base.glob("*.npz"), *reference.glob("*.png")]
        artifacts.extend(path for path in train_inputs.rglob("*") if path.is_file())
        write(stage / "protocol.json", dict(
            cases=[case], input_manifest_sha256=sha(root / "input_manifest.json"),
            artifacts={str(path.relative_to(stage)): sha(path) for path in sorted(artifacts)},
            **{k: config[k] for k in ("doses", "train_arm_families", "detector_min_paired_coverage",
                                     "face_lpips_raster", "raster", "fps", "lag_history", "train_steps")}
        ))
    print(f"Locked {clip['key']}: {len(rows)} reconstruction frames and {len(trained_frames)} training frames", flush=True)
    return [assay / "protocol.json"]


def check_mica_references(config, clip, records):
    reference = config["mica_reference"]
    original = Path(reference["run"])
    original_assay = original / "clips" / clip["key"] / "assay"
    protocol = original_assay / "protocol.json"
    receipt = read(original / "receipts" / clip["key"] / "lock.json")
    if (receipt["plan_sha256"] != reference["plan_sha256"]
            or sha(protocol) != receipt["artifacts"][str(protocol.relative_to(original))]):
        raise ValueError(f"The MICA protocol lock changed: {protocol}")
    frames = original_assay / "mica" / clip["key"] / "frames.json"
    if sha(frames) != read(protocol)["artifacts"][str(frames.relative_to(original_assay))]:
        raise ValueError(f"The MICA scoring frame manifest changed: {frames}")
    keys = ("source_frame", "timestep", "camera", "split", "reference_sha256", "alpha_sha256")
    original_records = read(frames)
    if config["profile"] == "smoke":
        original_records = original_records[:config["score_frame_limit"]]
    matched = lambda rows: [tuple(row[key] for key in keys) for row in rows]
    if matched(original_records) != matched(records):
        raise ValueError(f"SMIRK and MICA scoring frames or target pixels differ for {clip['key']}")


def training_args(config, seed):
    steps = config["train_steps"]
    return [
        "--eval", "--bind_to_mesh", "--white_background", "--not_finetune_flame_params", "-r", "2",
        "--sh_degree", "0", "--lambda_scale", "1", "--lambda_xyz", "0.01", "--scaling_lr", "0.005",
        "--scene_extent", str(config["scene_extent"]), "--iterations", str(steps), "--interval", str(steps),
        "--test_iterations", str(steps + 1), "--position_lr_max_steps", str(steps),
        "--densify_from_iter", "500", "--densification_interval", "100", "--densify_until_iter", "2500",
        "--opacity_reset_interval", "3000", "--seed", str(seed),
    ]


def verify_flame(checkpoint, state, flame):
    expected, saved = read_state(state, flame), read_state(checkpoint / "flame_param.npz", flame)
    for key, values in expected.items():
        rows = values if key in ("shape", "static_offset") else values[START:]
        np.testing.assert_array_equal(rows.reshape(saved[key].shape), saved[key])


def compare_train_artifacts(archived, staged):
    for path in sorted(staged.rglob("*")):
        if not path.is_file():
            continue
        previous = archived / path.relative_to(staged)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as actual, np.load(previous, allow_pickle=False) as expected:
                if set(actual.files) != set(expected.files):
                    raise ValueError(f"FLAME parameters differ in {previous}")
                for key in expected.files:
                    np.testing.assert_array_equal(expected[key], actual[key])
        elif read(previous) != read(path):
            raise ValueError(f"Training frame membership, order or camera differs in {previous}")


def archived_model(config, clip, root, base, seed, arm, state, flame, fingerprint):
    batch = clip["model_archive"]
    if not batch or arm not in ("clean", "lower_face", "lag"):
        return None
    batch = Path(batch)
    session = read(batch / "protocol.json")
    legacy = "chin" if arm == "lower_face" else arm
    old_base = batch / "mica" / clip["subject"]
    old_model = checkpoint_path(old_base, seed, legacy, config["train_steps"])
    old_log = old_model.parents[1] / "train.log"
    historic_runtime = read(Path(config["archive"]) / "runtime_environment.json")["runtimes"]["gaussian-avatars"]
    if (session["repos"]["ga"] != fingerprint["repositories"]["ga"]
            or session["flame_sha256"] != fingerprint["assets"][str(Path(config["ga_root"]) / "flame_model/assets/flame/generic_model.pkl")]
            or session["train_steps"] != config["train_steps"] or session["scene_extent"] != config["scene_extent"]
            or historic_runtime["torch"] != fingerprint["torch"] or historic_runtime["torch_cuda"] != fingerprint["cuda"]
            or historic_runtime["numpy"] != fingerprint["ga_packages"]["numpy"]):
        raise ValueError("Archived GA build, runtime or recipe differs. Set --fresh on a new run to train all arms.")
    archive_provenance = read(Path(config["archive"]) / "input_provenance.json")
    if archive_provenance["repositories"]["rasterizer"] != fingerprint["repositories"]["rasterizer"]:
        raise ValueError("Archived CUDA rasterizer source differs. Use --fresh for new matched fits.")
    current = read(root / "input_manifest.json")["files"]
    directory = input_dir(clip, root) / "mica"
    splits, _ = load_clip(directory)
    previous = session["datasets"][f"mica/{clip['key']}"]
    transforms = {split: current[str(directory / f"transforms_{split}.json")] for split in splits}
    frames = [dict(source_frame=idx, rgb_sha256=current[str(rgb)], flame_sha256=current[str(mesh)],
                   alpha_sha256=current[str(directory / frame["fg_mask_path"])])
              for entries in splits.values() for frame, rgb, mesh, _, idx in entries]
    if transforms != previous["transforms"] or frames != previous["frames"]:
        raise ValueError(f"Archived source inputs differ for {clip['key']}")
    compare_train_artifacts(old_base / "train_inputs" / legacy, base / "train_inputs" / arm)
    marker = read(old_model.parents[1] / "verified.json")
    if marker != dict(seed=seed, arm=legacy, steps=config["train_steps"], gaussian_sha256=sha(old_model / "point_cloud.ply")):
        raise ValueError(f"Unverified archived checkpoint {old_model}")
    with old_log.open() as stream:
        previous_command = json.loads(stream.readline())
    expected = training_args(config, seed)
    # Historical logs record the same scientific flags, with a separate viewer port.
    filtered = previous_command[previous_command.index("--eval"):]
    port = filtered.index("--port")
    del filtered[port:port + 2]
    if filtered != expected:
        raise ValueError(f"Archived training arguments changed in {old_log}")
    verify_flame(old_model, state, flame)
    return old_model


def model(config, clip, root, args, fingerprint):
    import torch
    from scene.dataset_readers import readCamerasFromTransforms

    ga = Path(config["ga_root"])
    assay = root / "assay"
    lock_info = read(assay / "protocol.json")
    case = lock_info["cases"][0]
    base = assay / case["tracker"] / clip["subject"] / clip["sequence"]
    refs = assay / "reference" / clip["subject"] / clip["sequence"]
    seed, arm = args.seed, args.arm
    training = base / "train_inputs" / arm
    state = base / f"{'clean' if arm == 'clean' else arm + '_high'}.npz"
    names = ["clean"]
    names.extend([f"{family}_{grade}" for family in config["doses"] for grade in ("low", "high")]
                 if arm == "clean" else [f"{arm}_high"])
    locked_paths = [base / "frames.json", *(base / f"{name}.npz" for name in names),
                    state, *sorted(p for p in training.rglob("*") if p.is_file())]
    records = read(base / "frames.json")
    for path in dict.fromkeys(locked_paths):
        if sha(path) != lock_info["artifacts"][str(path.relative_to(assay))]:
            raise ValueError(f"Locked clip artifact changed: {path}")
    original_pixels = {str(Path(name).resolve()): digest
                       for name, digest in read(root / "input_manifest.json")["files"].items()}
    for split in ("train", "val", "test"):
        document = read(training / f"transforms_{split}.json")
        for frame in document["frames"]:
            for key in ("file_path", "fg_mask_path"):
                path = Path(frame[key])
                if sha(path) != original_pixels[str(path)]:
                    raise ValueError(f"Original training pixels changed: {path}")
    for record in records:
        name = record["filename"]
        paths = {refs / name: record["reference_sha256"], refs / f"{Path(name).stem}_alpha.png": record["alpha_sha256"]}
        if any(sha(path) != digest for path, digest in paths.items()):
            raise ValueError(f"Locked scoring pixels changed for {clip['key']}/{name}")
    flame = load_flame(ga, torch.device("cpu"))
    work = checkpoint_path(base, seed, arm, config["train_steps"])
    model_dir = work.parents[1]
    verified = base / "checked_models" / f"seed_{seed}" / f"{arm}.json"
    if verified.is_file():
        prior = read(verified)
        checkpoint = Path(prior["checkpoint"])
        if sha(checkpoint / "point_cloud.ply") != prior["ply_sha256"] or sha(checkpoint / "flame_param.npz") != prior["flame_sha256"]:
            raise ValueError(f"Verified checkpoint changed: {checkpoint}")
    else:
        checkpoint = archived_model(config, clip, root, base, seed, arm, state, flame, fingerprint)
        archive_used = checkpoint is not None
        if checkpoint is None:
            retire(model_dir, args)
            model_dir.mkdir(parents=True)
            command([sys.executable, "-B", ga / "train.py", "-s", training, "-m", model_dir,
                     *training_args(config, seed), "--port", "0"], cwd=ga)
            model_args = ast.parse((model_dir / "cfg_args").read_text(), mode="eval").body
            parsed = {item.arg: ast.literal_eval(item.value) for item in model_args.keywords}
            if parsed["seed"] != seed or not parsed["not_finetune_flame_params"] or parsed["scene_extent"] != config["scene_extent"]:
                raise ValueError("GA checkpoint settings disagree with the locked plan")
            checkpoint = work
            verify_flame(checkpoint, state, flame)
        write(verified, dict(checkpoint=str(checkpoint), archive=archive_used, seed=seed, arm=arm,
                             steps=config["train_steps"], ply_sha256=sha(checkpoint / "point_cloud.ply"),
                             flame_sha256=sha(checkpoint / "flame_param.npz")))
    output = base / "renders" / f"seed_{seed}" / arm
    if not output.exists():
        dataset = case["clips"][0]["dataset"]
        cameras = readCamerasFromTransforms(dataset, "transforms_train.json", True)
        cameras = [cameras[record["record_index"]] for record in records]
        setup = SimpleNamespace(ga_root=ga, sh_degree=0, resolution=2, white_background=True)
        gaussians, views, pipeline, background = load_renderer(setup, records, cameras, checkpoint / "point_cloud.ply")
        with new_dataset(output) as temporary:
            render_conditions(gaussians, views, pipeline, background, [base / f"{key}.npz" for key in names],
                              temporary, records, flame, refs)
            renders = {name: {record["filename"]: sha(temporary / name / record["filename"])
                              for record in records} for name in names}
            write(temporary / "complete.json", dict(frames=len(records), conditions=names,
                                                      verified_model_sha256=sha(verified), render_sha256=renders))
    else:
        expected = dict(frames=len(records), conditions=names, verified_model_sha256=sha(verified))
        marker = read(output / "complete.json")
        if any(marker[key] != value for key, value in expected.items()):
            raise ValueError(f"Render bundle differs from the locked checkpoint: {output}")
    print(f"{clip['key']} seed {seed} {arm}: rendered {len(records)} frames × {len(names)} drives", flush=True)
    return [verified, output / "complete.json", checkpoint / "point_cloud.ply", checkpoint / "flame_param.npz"]


def scoring(config, root, stage):
    assay = root / "assay"
    locked = read(assay / "protocol.json")
    for case, _, base, _, records in score_protocol.jobs(assay, locked):
        validated_renders(base, case, locked, records)
    if stage == "landmarks":
        score_protocol.landmarks_stage(assay, locked, workers=2, references_only=False)
        output = [assay / "detector.json", *sorted(assay.rglob("*landmarks.json"))]
    else:
        score_protocol.score_rgb(assay, locked, device="cuda")
        output = [assay / "lpips.json", *sorted(assay.rglob("*_metrics.csv"))]
    if config.get("tracker") == "smirk":
        reference = config["mica_reference"]
        summary = Path(reference["run"]) / "results/summary.json"
        if sha(summary) != reference["summary_sha256"]:
            raise ValueError(f"The reference MICA score manifest changed: {summary}")
        key = "detector" if stage == "landmarks" else "lpips"
        if read(output[0]) != read(summary)[key]:
            raise ValueError(f"SMIRK and MICA use different {key} scoring assets")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage")
    parser.add_argument("task")
    parser.add_argument("--clip")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    run = args.run
    config = read(run / "plan.json")
    conda = Path(config["conda_root"])
    os.environ["PATH"] = os.pathsep.join([str(conda / "bin"), str(Path(sys.executable).parent), os.environ["PATH"]])
    ga = Path(config["ga_root"])
    sys.path.insert(0, str(ga))
    clip = next((clip for clip in config["clips"] if clip["key"] == args.clip), None)
    root = run / "clips" / args.clip if clip else None
    if args.stage in ("runtime", "lock", "model", "metrics"):
        import torch
        torch.set_num_threads(2)
    if args.stage in ("lock", "model"):
        os.chdir(ga)
    if args.stage == "runtime":
        artifacts = runtime(config, run)
    elif args.stage == "prepare":
        artifacts = prepare(config, clip, root, args)
    elif args.stage == "lock":
        artifacts = lock(config, clip, root)
    elif args.stage == "model":
        artifacts = model(config, clip, root, args, read(run / "runtime.json"))
    elif args.stage in ("landmarks", "metrics"):
        artifacts = scoring(config, root, args.stage)
    elif args.stage == "visuals":
        artifacts = visuals(config, clip, root)
    elif args.stage == "aggregate":
        artifacts = aggregate(config, run)
    else:
        raise ValueError(f"Unknown task {args.stage}")
    write(run / "receipts" / f"{args.task}.json",
          dict(task=args.task, plan_sha256=sha(run / "plan.json"),
               artifacts={str(path if not path.is_relative_to(run) else path.relative_to(run)): sha(path)
                          for path in artifacts}))


if __name__ == "__main__":
    main()
