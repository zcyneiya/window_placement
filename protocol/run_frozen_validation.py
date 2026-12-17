#!/usr/bin/env python3
"""AMI controlled layout experiment; no changes to the locked runner."""
import argparse
import hashlib
import inspect
import json
import math
import subprocess
import time
from pathlib import Path
from statistics import median

import run_layout_paired as original

import numpy as np
import torch
import torchaudio
from pyannote.core import SlidingWindow, SlidingWindowFeature
from pyannote.audio.core.inference import Inference
from pyannote.audio.utils.signal import Binarize
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
from scipy.ndimage import median_filter

def grids(samples, sr, rho):
    width, half = 16 * sr, round(1.6 * sr)
    ext = max(0, samples - width)
    dense = np.arange(1 + math.ceil(ext / half), dtype=np.int64) * half
    sparse = np.arange(1 + math.ceil(ext / (2 * half)), dtype=np.int64) * (2 * half)
    candidates = dense[1::2]
    k = min(len(candidates), math.ceil(rho * len(sparse)))
    idx = np.floor((np.arange(k) + .5) * len(candidates) / k).astype(int) if k else []
    extra = candidates[idx]
    offset = np.sort(np.r_[sparse, extra])
    uniform = np.rint(np.linspace(0, offset[-1], len(offset))).astype(np.int64)
    assert len(np.unique(offset)) == len(np.unique(uniform)) == len(offset)
    assert uniform[0] == offset[0] and uniform[-1] == offset[-1]
    return sparse, dense, extra, offset, uniform


def accumulate(values, starts, sr, width, frames, average):
    frames = SlidingWindow(start=0, duration=frames.duration, step=frames.step)
    positions = [frames.closest_frame(int(s) / sr + .5 * frames.duration) for s in starts]
    length = frames.closest_frame((int(starts[-1]) + width) / sr + .5 * frames.duration) + 1
    length = max(length, positions[-1] + values.shape[1])
    total = np.zeros((length, values.shape[2]), dtype=np.float32)
    counts = np.zeros_like(total) if average else None
    for pos, chunk in zip(positions, values):
        sl = slice(pos, pos + len(chunk))
        valid = ~np.isnan(chunk)
        total[sl] += np.where(valid, chunk, 0)
        if average:
            counts[sl] += valid
    if average:
        total /= np.maximum(counts, 1)
    return SlidingWindowFeature(total, frames)


def output_annotation(pipe, seg, emb, starts, sr, uri, regular_features=None):
    frames = pipe._segmentation.model._receptive_field
    if regular_features is not None:
        count = pipe.speaker_count(regular_features, frames, warm_up=(0., 0.))
    else:
        count = accumulate(seg.sum(axis=-1, keepdims=True), starts, sr, 16 * sr, frames, True)
        count.data = np.rint(count.data)
    count.data = np.minimum(count.data, pipe.max_speakers).astype(np.int8)
    hard, _, _ = pipe.clustering(embeddings=emb, segmentations=seg,
                                 min_clusters=pipe.min_speakers, max_clusters=pipe.max_speakers)
    hard[np.nansum(seg, axis=1) == 0] = -2
    if regular_features is not None:
        discrete, _ = pipe.reconstruct(regular_features, hard, count)
    else:
        clustered = np.full((*seg.shape[:2], max(0, np.max(hard) + 1)), np.nan)
        for i, labels in enumerate(hard):
            for label in np.unique(labels):
                if label >= 0:
                    clustered[i, :, label] = seg[i][:, labels == label].max(axis=1)
        votes = accumulate(clustered, starts, sr, 16 * sr, frames, False)
        missing = max(0, int(count.data.max()) - votes.data.shape[1])
        votes.data = np.pad(votes.data, ((0, 0), (0, missing)))
        order = np.argsort(-votes.data, axis=1)
        binary = np.zeros_like(votes.data)
        for i, n in enumerate(count.data[:, 0]):
            binary[i, order[i, :n]] = 1
        discrete = SlidingWindowFeature(binary, votes.sliding_window)
    ann = Binarize(onset=.5, offset=.5)(discrete)
    ann.uri = uri
    return ann, hard


def run(pipe, path, uri, method, trace=False):
    torch.cuda.synchronize()
    begin = last = time.perf_counter()
    stages = {}

    def mark(name):
        nonlocal last
        torch.cuda.synchronize()
        now = time.perf_counter()
        stages[name] = now - last
        last = now

    wave, sr = torchaudio.load(str(path))
    wave = wave[:1]
    assert sr == 16000
    width = 16 * sr
    mark("audio")
    file = {"waveform": wave, "sample_rate": sr}
    phase1 = method in ("serial", "batch")
    rho = int(method[-2:]) / 100 if method[-2:].isdigit() else .4
    sparse, dense, extra, offset, uniform = grids(wave.shape[-1], sr, rho)
    if method == "native_middle":
        starts = np.arange(1 + math.ceil(max(0, wave.shape[-1]-width) / round(width*.2/1.4))) * round(width*.2/1.4)
    else:
        starts = {"sparse": sparse, "dense": dense, "serial": offset, "batch": offset}.get(
            method, offset if method.startswith("o") else uniform)
    mark("selection")
    model = pipe._segmentation

    def cut(s):
        x = wave[:, int(s):int(s) + width]
        return torch.nn.functional.pad(x, (0, width - x.shape[-1]))

    def filtered(x):
        return median_filter(x, size=(1, 11, 1), mode="reflect") if pipe.apply_median_filtering else x

    def extract_seg(positions):
        return filtered(np.concatenate([
            model.infer(torch.stack([cut(s) for s in positions[i:i+model.batch_size]]), soft=False)
            for i in range(0, len(positions), model.batch_size)
        ]))

    def embeddings(positions, seg, serial=False):
        if serial:
            return np.stack([pipe.get_embeddings(
                file, SlidingWindowFeature(x[None], SlidingWindow(start=int(s)/sr, duration=16., step=16.)),
                exclude_overlap=pipe.embedding_exclude_overlap)[0] for s, x in zip(positions, seg)])
        group = math.lcm(model.batch_size, pipe.embedding_batch_size)
        parts = []
        for i in range(0, len(positions), group):
            chunk = positions[i:i+group]
            if len(chunk) == 0:
                continue
            packed = {"waveform": torch.cat([cut(s) for s in chunk], dim=-1), "sample_rate": sr}
            feats = SlidingWindowFeature(seg[i:i+len(chunk)], SlidingWindow(start=0, duration=16., step=16.))
            parts.append(pipe.get_embeddings(packed, feats, exclude_overlap=pipe.embedding_exclude_overlap))
        return np.concatenate(parts)

    if phase1:
        features = pipe.get_segmentations(file, soft=False)
        features.data = filtered(features.data)
        assert len(features.data) == len(sparse)
        slots = extract_seg(extra)
        mark("segmentation")
        base = pipe.get_embeddings(file, features, exclude_overlap=pipe.embedding_exclude_overlap)
        mark("base_embedding")
        vec = embeddings(extra, slots, serial=method == "serial")
        mark("extra_embedding")
        n = max(len(dense), 2*len(sparse)-1)
        seg = np.full((n, *slots.shape[1:]), np.nan, dtype=np.float32)
        emb = np.full((n, *vec.shape[1:]), np.nan, dtype=np.float32)
        seg[::2], emb[::2] = features.data, base
        ix = extra // round(1.6 * sr)
        seg[ix], emb[ix] = slots, vec
        regular = SlidingWindowFeature(seg, SlidingWindow(start=0, duration=16., step=1.6))
    else:
        seg = extract_seg(starts)
        mark("segmentation")
        emb = embeddings(starts, seg)
        mark("embedding")
        regular = None
    ann, hard = output_annotation(pipe, seg, emb, starts, sr, uri, regular)
    mark("cluster_reconstruct")
    data = dict(seconds=last-begin, stages=stages, starts_samples=starts.tolist(),
                valid_embeddings=int(np.isfinite(emb).all(axis=-1).sum()),
                tail_pad=int(max(0, int(starts[-1])+width-wave.shape[-1])))
    return ann, data, (seg, emb, hard) if trace else None


def parity(a, b, score, reference, uri):
    ann_a, info_a, (seg_a, emb_a, hard_a) = a
    ann_b, info_b, (seg_b, emb_b, hard_b) = b
    valid = np.isfinite(emb_a) & np.isfinite(emb_b)
    return dict(uri=uri, windows=info_a["starts_samples"] == info_b["starts_samples"],
                masks=bool(np.array_equal(seg_a, seg_b, equal_nan=True)),
                finite=bool(np.array_equal(np.isfinite(emb_a), np.isfinite(emb_b))),
                embeddings_close=bool(np.allclose(emb_a, emb_b, atol=1e-5, rtol=1e-5, equal_nan=True)),
                embedding_max_abs=float(np.max(np.abs(emb_a[valid]-emb_b[valid]), initial=0)),
                hard_labels=bool(np.array_equal(hard_a, hard_b)),
                rttm=ann_a.to_rttm() == ann_b.to_rttm(),
                activity_difference_percent=float(100*score(ann_a, ann_b, uem=reference)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=("validation-pilot", "validation"), required=True)
    ap.add_argument("--dataset", choices=("ami", "aishell4"), required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert len(manifest["holdout"]) == len(set(manifest["holdout"])) == {"ami": 16, "aishell4": 20}[args.dataset]
    assert set(manifest["holdout"]) == set(manifest["rows"])
    locked = [p for p in manifest["sha256"] if p.startswith("model/") or p == "embedding_model.bin"]
    assert len(locked) >= 3
    for p in locked:
        with open(p, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["sha256"][p], p
    out = args.out
    if not out.exists():
        out.mkdir()
    stamp = dict(phase=args.phase, dataset=args.dataset, repeats=args.repeats, manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                 script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    config = out / "config.json"
    if config.exists():
        assert json.loads(config.read_text()) == stamp
    else:
        config.write_text(json.dumps(stamp, indent=2))
    pipe = original.make_pipeline(.2)
    sources = [Path(inspect.getfile(Inference)), Path(inspect.getfile(pipe.__class__)),
               Path(inspect.getfile(pipe._audio.__class__)), Path(inspect.getfile(pipe.clustering.__class__))]
    (out / "sources.json").write_text(json.dumps({str(k): hashlib.sha256(k.read_bytes()).hexdigest()
                                                 for k in sources}, indent=2))
    meetings = manifest["holdout"]
    if args.phase == "validation-pilot":
        meetings = [min(meetings, key=lambda m: manifest["rows"][m]["duration"])]
    methods = ["sparse", "o40", "u40", "dense"]
    warmed = set()
    for i, uri in enumerate(meetings):
        row = manifest["rows"][uri]
        for k in ("audio", "reference", "uem"):
            p = row[k]
            with open(p, "rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["sha256"][p], p
        folder = out / uri
        folder.mkdir(exist_ok=True)
        trace = {}
        for repeat in range(args.repeats):
            n = (i+repeat) % len(methods)
            order = methods[n:] + methods[:n]
            if (i+repeat)//len(methods) % 2:
                order.reverse()
            for method in order:
                prefix = folder / f"{method}_{repeat}"
                j, r = prefix.with_suffix(".json"), prefix.with_suffix(".rttm")
                if r.exists() and j.exists() and args.phase == "validation":
                    continue
                gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                               "--format=csv,noheader"], text=True).strip()
                if method not in warmed:
                    run(pipe, row["audio"], uri, method)
                    warmed.add(method)
                ann, data, evidence = run(pipe, row["audio"], uri, method,
                                          trace=repeat == 0 and method in ("serial","batch","o40"))
                j.write_text(json.dumps(dict(data, gpu_before=gpu, order=order)))
                r.write_text(ann.to_rttm())
                if evidence is not None:
                    trace[method] = (ann, data, evidence)
                print(uri, method, repeat, round(data["seconds"], 3), len(data["starts_samples"]), flush=True)
        uem = load_uem(row["uem"])[uri]
        if "serial" in trace and "batch" in trace:
            results = [parity(trace["serial"], trace["batch"], DiarizationErrorRate(skip_overlap=False), uem, uri)]
            if "o40" in trace:
                ann, info, (seg, emb, hard) = trace["serial"]
                idx = np.asarray(info["starts_samples"]) // 25600
                compact = ann, info, (seg[idx], emb[idx], hard[idx])
                results.append(parity(compact, trace["o40"], DiarizationErrorRate(skip_overlap=False), uem, uri))
            (folder / "parity.json").write_text(json.dumps(results, indent=2))
    for uri in meetings:
        o, u = (json.loads((out / uri / f"{m}_0.json").read_text()) for m in ("o40", "u40"))
        x, y = o["starts_samples"], u["starts_samples"]
        assert len(x) == len(y) and x[0] == y[0] and x[-1] == y[-1] and o["tail_pad"] == u["tail_pad"], uri
    summary = {}
    for method in methods:
        pooled_der, pooled_jer = DiarizationErrorRate(collar=0, skip_overlap=False), JaccardErrorRate(collar=0, skip_overlap=False)
        rows = []
        for uri in meetings:
            source = out / uri
            row = manifest["rows"][uri]
            ref, uem = load_rttm(row["reference"])[uri], load_uem(row["uem"])[uri]
            records = [json.loads((source / f"{method}_{i}.json").read_text()) for i in range(args.repeats)]
            hypotheses = [(source / f"{method}_{i}.rttm").read_bytes() for i in range(args.repeats)]
            assert len(set(hypotheses)) == 1, (uri, method, "unstable RTTM")
            assert len({tuple(x["starts_samples"]) for x in records}) == 1
            ann = load_rttm(source / f"{method}_0.rttm").get(uri)
            if ann is None:
                from pyannote.core import Annotation
                ann = Annotation(uri=uri)
            rows.append(dict(uri=uri, group=row["group"], der=100*pooled_der(ref, ann, uem=uem),
                             jer=100*pooled_jer(ref, ann, uem=uem), count_error=len(ann.labels())-len(ref.labels()),
                             windows=len(records[0]["starts_samples"]), embeddings=records[0]["valid_embeddings"],
                             stable_rttm=len(set(hypotheses)) == 1, seconds=median(x["seconds"] for x in records),
                             stage_medians={s:median(x["stages"][s] for x in records) for s in records[0]["stages"]}))
        seconds = sum(r["seconds"] for r in rows)
        summary[method] = dict(der=100*abs(pooled_der), jer=100*abs(pooled_jer), seconds=seconds,
                               rtf=seconds/sum(manifest["rows"][r["uri"]]["duration"] for r in rows),
                               mae=float(np.mean([abs(r["count_error"]) for r in rows])),
                               missing_speakers=sum(r["count_error"] < 0 for r in rows),
                               excess_speakers=sum(r["count_error"] > 0 for r in rows),
                               windows=sum(r["windows"] for r in rows), embeddings=sum(r["embeddings"] for r in rows),
                               stable=sum(r["stable_rttm"] for r in rows), meetings=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("COMPLETE", args.phase, flush=True)


if __name__ == "__main__":
    main()
