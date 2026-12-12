"""Structured same-sentence metrics and paired review material."""

import csv
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from same_sentence import read, sha, write
from run_protocol import decode, new_dataset
from score_protocol import ARTICULATION, METRICS, PRIMARY, conditions, jobs, psnr, read_image, slice_box

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_tracking import write_csv
from ga_mesh_utils import project_vertices


def csv_file(destination, rows):
    write_csv(destination, tuple(rows[0]), rows)


def geometry(base, variants, flame, rows, chin):
    indices = [row[2]["timestep_index"] for row in rows]
    baseline, landmarks = decode(flame, variants["clean"], indices)
    baseline_neutral, _ = decode(flame, variants["clean"], [indices[0]], neutral=True)
    baseline_jaw = Rotation.from_rotvec(variants["clean"]["jaw_pose"][indices])
    projected = [project_vertices(v, row[2], size=(256, 256))[0] for v, row in zip(baseline, rows)]
    regions = {"face": flame.mask.v.face.numpy(), "lip": flame.mask.v.lips.numpy(), "chin": chin}
    output = []
    for treatment, state in variants.items():
        vertices, _ = decode(flame, state, indices)
        xyz = np.linalg.norm(vertices - baseline, axis=-1) * 1000
        neutral, _ = decode(flame, state, [indices[0]], neutral=True)
        neutral_chin = np.linalg.norm(neutral[0, chin] - baseline_neutral[0, chin], axis=-1) * 1000
        jaw_delta = np.rad2deg((baseline_jaw.inv() * Rotation.from_rotvec(state["jaw_pose"][indices])).magnitude())
        uv = [np.linalg.norm(project_vertices(v, row[2], size=(256, 256))[0] - reference, axis=-1)
              for v, row, reference in zip(vertices, rows, projected)]
        np.savez_compressed(base / f"{treatment}.npz", **state)
        if not np.isfinite(uv).all():
            raise ValueError(f"Nonfinite mesh reprojection for {treatment} at {base}")
        for row, physical, pixel, jaw in zip(rows, xyz, uv, jaw_delta):
            record = dict(treatment=treatment, timestep=row[2]["timestep_index"], source_frame=row[-1],
                          jaw_delta_deg=float(jaw), neutral_chin_rms_mm=float(np.sqrt(np.mean(neutral_chin ** 2))))
            for region, selector in regions.items():
                for unit, displacement in (("mm", physical[selector]), ("px", pixel[selector])):
                    record[f"{region}_rms_{unit}"] = float(np.sqrt(np.mean(displacement ** 2)))
                    record[f"{region}_p95_{unit}"] = float(np.quantile(displacement, .95))
            output.append(record)
    csv_file(base / "geometry.csv", output)
    return baseline, landmarks


def validated_renders(base, case, protocol, records):
    renders = base / "renders"
    expected = {record["filename"] for record in records}
    for seed, arm, drive in conditions(case, protocol):
        root = renders / f"seed_{seed}" / arm
        fingerprint = read(root / "complete.json")["render_sha256"][drive]
        if fingerprint.keys() != expected or {p.name for p in (root / drive).glob("*.png")} != expected:
            raise ValueError(f"Render frame count or IDs disagree at {root / drive}")
        for name, digest in fingerprint.items():
            if sha(root / drive / name) != digest:
                raise ValueError(f"Render contents changed: {root / drive / name}")


def additional_metrics(base, reference, records, key):
    seed, arm, drive = key
    parent = base / "renders" / f"seed_{seed}" / arm
    with (parent / f"{drive}_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["source_frame"]) for row in rows] != [record["source_frame"] for record in records]:
        raise ValueError(f"Metric frame order disagrees with the manifest in {parent}")
    ref_landmarks = read(reference / "landmarks.json")
    reference_distances = [entry["interocular_px"] for entry in ref_landmarks.values() if entry]
    reference_median = median(reference_distances) if reference_distances else None
    positions = parent / f"{drive}_landmarks.json"
    render_landmarks = read(positions) if positions.exists() else {}
    for row, record in zip(rows, records):
        name = record["filename"]
        item = {metric: float(value) if value else None for metric, value in row.items() if metric != "source_frame"}
        if any(value is not None and not math.isfinite(value) for value in item.values()):
            raise ValueError(f"Nonfinite image metric at {parent / drive / name}")
        landmarks = ref_landmarks[name]
        render = render_landmarks.get(name)
        item.update(source_frame=record["source_frame"], aperture_error_px=None, signed_aperture_pp=None,
                    aperture_clip_scale_error_pp=None)
        if landmarks and render:
            item["aperture_error_px"] = abs(render["aperture_px"] - landmarks["aperture_px"])
            item["signed_aperture_pp"] = item["rendered_aperture_pp"] - item["reference_aperture_pp"]
            item["aperture_clip_scale_error_pp"] = 100 * item["aperture_error_px"] / reference_median
        diff = np.square(read_image(parent / drive / name) - read_image(reference / name))
        matte = read_image(reference / f"{Path(name).stem}_alpha.png", "L")
        for region in ("face", "mouth", "chin"):
            box = record["chin_box"] if region == "chin" else landmarks[f"{region}_box"] if landmarks else None
            value = None
            if box is not None:
                mask = slice_box(matte, box)
                if mask.sum() > 0:
                    value = psnr((slice_box(diff, box) * mask[..., None]).sum() / (3 * mask.sum()))
            item[f"{region}_alpha_psnr_db"] = value
        yield item


def paired(values, cells, metric, minimum):
    rows = list(zip(*(values[key] for key in cells)))
    usable = [row for row in rows if all(item[metric] is not None for item in row)]
    estimates = [mean(item[metric] for item in column) for column in zip(*usable)] if usable else None
    if metric.startswith(("aperture_", "signed_aperture_")) and len(usable) / len(rows) < minimum:
        estimates = None
    return len(usable), len(rows), estimates


def analysis_rows(config, case, sequence, values):
    label = dict(subject=case["subject"], sequence=sequence, tracker=case["tracker"])
    minimum = config["detector_min_paired_coverage"]
    dose_rows, crossed_rows = [], []
    diagnostics = ("aperture_error_px", "aperture_clip_scale_error_pp", "signed_aperture_pp", "face_alpha_psnr_db",
                   "mouth_alpha_psnr_db", "chin_alpha_psnr_db")
    for seed in config["seeds"]:
        for family, doses in config["doses"].items():
            primary = PRIMARY[family]
            drive = f"{family}_high"
            cells = [(seed, "clean", name) for name in ("clean", f"{family}_low", drive)]
            cross = [cells[0], cells[2], (seed, family, "clean"), (seed, family, drive)]
            identity = dict(**label, seed=seed, family=family)
            metrics = [*METRICS, *diagnostics]
            if family not in ARTICULATION:
                metrics = [key for key in metrics if "aperture" not in key]
            for metric in metrics:
                n, total, scores = paired(values, cells, metric, minimum)
                dose_rows.append(dict(**identity, metric=metric, primary=metric == primary,
                                      paired_frames=n, total_frames=total, low_dose=doses[0], high_dose=doses[1],
                                      zero=scores[0] if scores else None,
                                      low_minus_zero=scores[1] - scores[0] if scores else None,
                                      high_minus_zero=scores[2] - scores[0] if scores else None))
                n, total, scores = paired(values, cross, metric, minimum)
                cc, cp, pc, pp = scores or (None,) * 4
                # Signed traces are descriptive and have no monotonic quality direction.
                quality = 1 if metric.endswith("_db") else -1
                valid = scores is not None and metric != "signed_aperture_pp"
                crossed_rows.append(dict(
                    **identity, metric=metric, primary=metric == primary,
                    paired_frames=n, total_frames=total, cc=cc, cp=cp, pc=pc, pp=pp,
                    sensitivity=quality * (cc - cp) if valid else None,
                    reconstruction_penalty=quality * (cc - pp) if valid else None,
                    recovery=quality * (pp - cp) if valid else None,
                    clean_drive_effect=quality * (pc - cc) if valid else None,
                    interaction=quality * ((pp - cp) - (pc - cc)) if valid else None,
                ))
    return dose_rows, crossed_rows


def summaries(crossed):
    contrasts = ("sensitivity", "reconstruction_penalty", "recovery", "clean_drive_effect", "interaction")
    groups = {}
    for row in crossed:
        key = (row["sequence"], row["family"], row["metric"], row["primary"])
        groups.setdefault(key, {}).setdefault(row["subject"], []).append(row)
    output = []
    for (sequence, family, metric, primary), subjects in groups.items():
        for contrast in contrasts:
            per_subject = {subject: [row[contrast] for row in rows if row[contrast] is not None]
                           for subject, rows in subjects.items()}
            scores = {subject: mean(values) for subject, values in per_subject.items() if values}
            output.append(dict(
                sequence=sequence, family=family, metric=metric, primary=primary, contrast=contrast,
                subject_means=scores, planned_subjects=len(subjects), valid_subjects=len(scores),
                seed_counts={subject: len(values) for subject, values in per_subject.items()},
                seed_ranges={subject: [min(values), max(values)] for subject, values in per_subject.items() if values},
                median=median(scores.values()) if scores else None,
                range=[min(scores.values()), max(scores.values())] if scores else None,
                leave_one_subject_out={subject: median(v for key, v in scores.items() if key != subject)
                                       for subject in scores if len(scores) > 1},
            ))
    return output


def compare_sentences(summary):
    groups = {(row["sequence"], row["family"], row["metric"], row["contrast"]): row for row in summary if row["primary"]}
    output = []
    for (sequence, family, metric, contrast), base in groups.items():
        other = groups.get(("SEN-09", family, metric, contrast))
        if sequence != "SEN-01" or other is None:
            continue
        paired_subjects = base["subject_means"].keys() & other["subject_means"].keys()
        for subject in sorted(paired_subjects):
            first, ninth = base["subject_means"][subject], other["subject_means"][subject]
            output.append(dict(subject=subject, family=family, metric=metric, contrast=contrast,
                               sen01=first, sen09=ninth, sen09_minus_sen01=ninth - first))
    return output


def aggregate(config, run):
    frames, doses, crossed, geometry_rows = [], [], [], []
    scorer = None
    reused_models = 0
    new_models = 0
    for clip in config["clips"]:
        assay = run / "clips" / clip["key"] / "assay"
        protocol = read(assay / "protocol.json")
        fingerprint = [read(assay / name) for name in ("detector.json", "lpips.json")]
        if scorer is not None and fingerprint != scorer:
            raise ValueError(f"Metric provenance changed across clips at {assay}")
        scorer = fingerprint
        for case, sequence, base, reference, records in jobs(assay, protocol):
            for checkpoint in (base / "checked_models").glob("*/*.json"):
                if read(checkpoint)["archive"]:
                    reused_models += 1
                else:
                    new_models += 1
            with (base / "geometry.csv").open(newline="") as stream:
                geometry_rows.extend(dict(subject=case["subject"], sequence=sequence, **row)
                                     for row in csv.DictReader(stream))
            values = {}
            for key in conditions(case, protocol):
                values[key] = list(additional_metrics(base, reference, records, key))
                seed, arm, drive = key
                frames.extend(dict(subject=case["subject"], sequence=sequence, seed=seed, train_arm=arm,
                                   drive=drive, **row) for row in values[key])
            dose, cross = analysis_rows(config, case, sequence, values)
            doses.extend(dose)
            crossed.extend(cross)
    summary = summaries(crossed)
    comparison = compare_sentences(summary)
    result = run / "results"
    if not result.exists():
        with new_dataset(result) as stage:
            for name, rows in (("per_frame", frames), ("geometry", geometry_rows), ("dose_response_by_seed", doses),
                               ("four_cells_by_seed", crossed), ("sen09_vs_sen01", comparison)):
                if rows:
                    csv_file(stage / f"{name}.csv", rows)
            tracking = {"tracker": config.get("tracker", "mica")}
            if "mica_reference" in config:
                tracking["mica_reference"] = config["mica_reference"]
            write(stage / "summary.json", dict(**tracking, profile=config["profile"], clips=len(config["clips"]),
                        render_streams=len({(r["subject"], r["sequence"], r["seed"], r["train_arm"], r["drive"]) for r in frames}),
                        metric_rows=len(frames), four_cell_rows=len(crossed), models_reused=reused_models,
                        new_models=new_models,
                        aperture_coverage_floor=config["detector_min_paired_coverage"],
                        detector=scorer[0], lpips=scorer[1], contrasts=summary,
                        plan_sha256=sha(run / "plan.json")))
    elif read(result / "summary.json")["plan_sha256"] != sha(run / "plan.json"):
        raise ValueError("Result directory belongs to a different plan")
    return sorted(result.iterdir())


def panel_frame(paths, labels, boxes, title):
    from PIL import Image, ImageDraw

    panel = Image.new("RGB", (256 * len(paths), 376), (25, 25, 25))
    draw = ImageDraw.Draw(panel)
    draw.text((7, 4), title, fill="white")
    for i, (path, label) in enumerate(zip(paths, labels)):
        x = 256 * i
        draw.text((x + 7, 23), label, fill="white")
        with Image.open(path) as source:
            image = source.convert("RGB")
        panel.paste(image, (x, 42))
        for j, box in enumerate(boxes):
            crop = image.crop(box)
            crop.thumbnail((114, 62))
            panel.paste(crop, (x + j * 128 + 7, 300))
            draw.text((x + j * 128 + 7, 362), ("Mouth", "Chin")[j], fill="white")
    return panel


def visuals(config, clip, root):
    from PIL import Image

    assay = root / "assay"
    protocol = read(assay / "protocol.json")
    case, sequence, base, reference, records = next(jobs(assay, protocol))
    target = root / "visuals"
    if target.exists():
        if read(target / "manifest.json")["protocol_sha256"] != sha(assay / "protocol.json"):
            raise ValueError("Visual bundle belongs to a different frame lock")
        return sorted(target.iterdir())
    ref = read(reference / "landmarks.json")
    good = [i for i, row in enumerate(records) if ref[row["filename"]] is not None]
    valid_pairs = [(i - 1, i) for i in good if i > 0 and ref[records[i - 1]["filename"]] is not None]

    def aperture(i):
        features = ref[records[i]["filename"]]
        return features["aperture_px"] / features["interocular_px"]

    selected = set()
    if good:
        selected.update([min(good, key=aperture), max(good, key=aperture)])
    if valid_pairs:
        _, fast = max(valid_pairs, key=lambda pair: abs(aperture(pair[1]) - aperture(pair[0])))
        selected.add(fast)
    labels = ("Reference", "CC  Clean + clean", "CP  Clean + perturbed",
              "PC  Perturbed + clean", "PP  Perturbed + perturbed")
    start = records[0]["source_frame"] / config["fps"]
    video = clip["video"]
    if sha(video) != clip["video_sha256"]:
        raise ValueError(f"Source video changed before visual export: {video}")
    audio_stream = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                            "-show_entries", "stream=index", "-of", "csv=p=0", video], text=True).strip()
    with new_dataset(target) as stage:
        for seed in config["seeds"]:
            for family in config["doses"]:
                rendered = base / "renders" / f"seed_{seed}"
                high = f"{family}_high"
                sources = (reference, rendered / "clean/clean", rendered / "clean" / high,
                           rendered / family / "clean", rendered / family / high)
                stem = f"seed_{seed}_{family}"
                ffmpeg = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", "1280x376", "-r", str(config["fps"]), "-i", "pipe:0"]
                if audio_stream:
                    ffmpeg.extend(["-ss", str(start), "-i", video, "-map", "0:v:0", "-map", "1:a:0",
                                   "-c:a", "aac", "-af", "apad", "-shortest"])
                ffmpeg.extend(["-t", str(len(records) / config["fps"]), "-c:v", "libx264",
                               "-threads", "2", "-pix_fmt", "yuv420p", str(stage / f"{stem}.mp4")])
                sheet = Image.new("RGB", (1280, 376 * len(selected))) if selected else None
                fds = tuple(sorted(set(map(int, os.environ["STUDY_LEASES"].split(","))))) if "STUDY_LEASES" in os.environ else ()
                with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE, pass_fds=fds) as encoder:
                    with encoder.stdin as stream:
                        for i, row in enumerate(records):
                            name = row["filename"]
                            chin = row["chin_box"]
                            mouth = ref[name]["mouth_box"] if ref[name] else chin
                            timestamp = row["source_frame"] / config["fps"]
                            image = panel_frame([source / name for source in sources], labels, (mouth, chin),
                                                f"{case['subject']} {sequence}  /  {family}  /  seed {seed}  /  frame {row['source_frame']}  /  {timestamp:.2f} s")
                            stream.write(image.tobytes())
                            if sheet and i in selected:
                                sheet.paste(image, (0, 376 * sorted(selected).index(i)))
                    if encoder.wait():
                        raise RuntimeError(f"Video encoding failed for {clip['key']}/{stem}")
                if sheet:
                    sheet.save(stage / f"{stem}_contact.png")
        write(stage / "manifest.json", dict(protocol_sha256=sha(assay / "protocol.json"),
                                             audio=bool(audio_stream), first_reference_seconds=start,
                                             frames=len(records),
                                             contact_source_frames=[records[i]["source_frame"] for i in sorted(selected)]))
    return sorted(target.iterdir())
