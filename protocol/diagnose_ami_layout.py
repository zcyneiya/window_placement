"""Decompose frozen AMI layout scores without executing model inference."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

PARTS = ("missed detection", "false alarm", "confusion")
FIELDS = ("total", *PARTS)
REGIONS = ("silence", "single", "overlap")
METHODS = ("sparse", "middle", "offset", "dense")
CASES = {"IB4002": 1, "ES2011c": -1}


def check(a, b):
    if not isclose(a, b, abs_tol=1e-6, rel_tol=0):
        raise ValueError(f"Score mismatch: {a!r} != {b!r}")


def renamed(annotation, generator):
    converted = annotation.rename_labels(generator=generator)
    reverse = {converted[segment, track]: label
               for segment, track, label in annotation.itertracks(yield_label=True)}
    return converted, reverse


def region_scores(ref, hyp, uem, mapping):
    events = defaultdict(list)
    for side, annotation in enumerate((ref, hyp)):
        for segment, _, label in annotation.itertracks(yield_label=True):
            key = label if side == 0 else mapping.get(label, ("unmatched", label))
            events[segment.start].append((side, key, 1))
            events[segment.end].append((side, key, -1))
    for segment in uem.support():
        events[segment.start].append((2, None, 1))
        events[segment.end].append((2, None, -1))
    active = [Counter(), Counter(), Counter()]
    out = {r: dict.fromkeys((*FIELDS, "wall_seconds"), 0.0) for r in REGIONS}
    spans = []
    times = sorted(events)
    for start, end in zip(times, times[1:]):
        for side, key, delta in events[start]:
            active[side][key] += delta
            if not active[side][key]:
                del active[side][key]
        if not active[2]:
            continue
        a, b = set(active[0]), set(active[1])
        n, m = len(a), len(b)
        region = REGIONS[min(n, 2)]
        counts = (n, max(n-m, 0), max(m-n, 0), min(n, m)-len(a & b))
        for k, value in zip(FIELDS, counts):
            out[region][k] += value * (end-start)
        out[region]["wall_seconds"] += end-start
        spans.append((start, end, *counts[1:]))
    return out, spans


def speaker_scores(ref, hyp, ref_names, hyp_names, mapping):
    rows = {}
    for label in ref.labels():
        r = ref.label_timeline(label)
        match = mapping.get(label)
        h = hyp.label_timeline(match) if match is not None else None
        ref_time = r.duration()
        intersection = r.crop(h).duration() if h is not None else 0.0
        union = r.union(h).support().duration() if h is not None else ref_time
        uncovered = ref_time - intersection
        extra = h.duration() - h.crop(r).duration() if h is not None else 0.0
        rows[ref_names[label]] = dict(hypothesis=hyp_names.get(match), reference_seconds=ref_time,
                                     intersection=intersection, union=union, uncovered=uncovered,
                                     extra=extra, missed_part=100*uncovered/union,
                                     extra_part=100*extra/union, jer=100*(uncovered+extra)/union)
    return rows


def pooled(rows, method):
    ms = [r["methods"][method] for r in rows]
    total = sum(r["der_seconds"]["total"] for r in ms)
    speakers = [s for r in ms for s in r["speakers"].values()]
    parts = {k: 100*sum(r["der_seconds"][k] for r in ms)/total for k in PARTS}
    regions = {}
    for name in REGIONS:
        sec = {k: sum(r["regions"][name][k] for r in ms) for k in (*FIELDS, "wall_seconds")}
        err = sum(sec[k] for k in PARTS)
        regions[name] = dict(seconds=sec, der=100*err/sec["total"] if sec["total"] else None,
                             contribution_pp=100*err/total)
    return dict(der=sum(parts.values()), der_parts_pp=parts, jer=mean(s["jer"] for s in speakers),
                jer_missed_part=mean(s["missed_part"] for s in speakers),
                jer_extra_part=mean(s["extra_part"] for s in speakers),
                unmatched=sum(s["hypothesis"] is None for s in speakers), speakers=len(speakers),
                ref_seconds=total, regions=regions)


def contrast(rows, baseline="offset"):
    o, m = (pooled(rows, name) for name in (baseline, "middle"))
    return dict(der=o["der"]-m["der"], jer=o["jer"]-m["jer"],
                mean_meeting_jer=mean(r["methods"][baseline]["jer"]-r["methods"]["middle"]["jer"] for r in rows),
                der_parts_pp={k: o["der_parts_pp"][k]-m["der_parts_pp"][k] for k in PARTS},
                region_contribution_pp={k: o["regions"][k]["contribution_pp"]-
                                        m["regions"][k]["contribution_pp"] for k in REGIONS},
                jer_missed_part=o["jer_missed_part"]-m["jer_missed_part"],
                jer_extra_part=o["jer_extra_part"]-m["jer_extra_part"])


def figure(rows, case_data, out, cases=CASES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#0072B2", "#D55E00", "#009E73", "#7851A9")
    groups = dict.fromkeys(row["group"] for row in rows)
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    for color, group in zip(colors, groups):
        idx = [i for i, r in enumerate(rows) if r["group"] == group]
        vals = [rows[i]["methods"]["offset"]["jer"]-rows[i]["methods"]["middle"]["jer"] for i in idx]
        ax.scatter(vals, idx, color=color, label=group, zorder=3)
        if idx[0]:
            ax.axhline(idx[0]-.5, color="#dddddd", lw=.7)
    ax.set(yticks=range(len(rows)), yticklabels=[r["meeting"] for r in rows],
           xlabel="JER difference (offset minus uniform, percentage points)")
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", lw=.9)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "paired_jer.svg")
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.7), layout="constrained")
    case_windows = {}
    for ax, (meeting, direction) in zip(axes, cases.items()):
        data = case_data[meeting]
        ref = data["reference"]
        ends = [segment.end for segment in ref.get_timeline()]
        # Rank illustrative one-minute bins by the signed difference in DER error seconds.
        def delta(start):
            return sum(sign*max(0, min(end, start+60)-max(begin, start))*(miss+fa+conf)
                       for name, sign in (("offset", 1), ("middle", -1))
                       for begin, end, miss, fa, conf in data[name]["spans"])
        start = max(range(0, int(max(ends))+1, 60), key=lambda t: direction*delta(t))
        case_windows[meeting] = dict(start=start, end=start+60, offset_minus_middle_error_seconds=delta(start))
        labels = ref.labels()
        for j, name in enumerate(("reference", "offset", "middle")):
            a = ref if j == 0 else data[name]["mapped"]
            for segment, _, label in a.itertracks(yield_label=True):
                begin, end = max(start, segment.start), min(start+60, segment.end)
                if end > begin:
                    pos = labels.index(label) if label in labels else len(labels)
                    ax.broken_barh([(begin, end-begin)], (j-.30+pos*.62/(len(labels)+1), .52/(len(labels)+1)),
                                   facecolors=f"C{pos}" if pos < len(labels) else "#888888", linewidth=0)
        ax.set(xlim=(start, start+60), yticks=(0, 1, 2), yticklabels=("Reference", "Offset", "Uniform"),
               title=f"{meeting} | selected minute by signed DER error difference", xlabel="Time (s)")
        ax.invert_yaxis()
        ax.legend(handles=[Line2D([0], [0], color=f"C{i}", lw=3, label=f"S{i+1}")
                           for i in range(len(labels))]+[Line2D([0], [0], color="#888888", lw=3, label="Unmatched")],
                  loc="upper right", bbox_to_anchor=(1, 1.32), ncol=6, frameon=False, fontsize=7)
    fig.savefig(out / "case_alignment.svg")
    if cases is not CASES:
        fig.savefig(out / "case_alignment.png", dpi=190)
    plt.close(fig)
    return case_windows


def main(root, out):
    manifest = json.loads((root / "inputs.json").read_text())
    original = json.loads((root / "summary.json").read_text())
    assert (root / "completed.txt").is_file() and len(manifest["holdout"]) == 18
    rows, case_data, hashes = [], defaultdict(dict), {}
    for i, meeting in enumerate(manifest["holdout"]):
        info = manifest["rows"][meeting]
        for name in ("reference", "uem"):
            path = info[name]
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == manifest["sha256"][path]
        ref = load_rttm(info["reference"])[meeting]
        uem = load_uem(info["uem"])[meeting]
        row = dict(meeting=meeting, group=info["group"], methods={})
        for method in METHODS:
            path = root / meeting / f"{method}_0.rttm"
            raw = path.read_bytes()
            assert all(raw == (path.parent / f"{method}_{j}.rttm").read_bytes() for j in (1, 2))
            hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
            hyp = load_rttm(str(path))[meeting]
            der, jer = (cls(collar=0, skip_overlap=False) for cls in (DiarizationErrorRate, JaccardErrorRate))
            d = der(ref, hyp, uem=uem, detailed=True)
            j = 100*jer(ref, hyp, uem=uem)
            rr, hh, scored = der.uemify(ref, hyp, uem=uem, collar=0, skip_overlap=False, returns_uem=True)
            a, a_names = renamed(rr, "string")
            b, b_names = renamed(hh, "int")
            mapping = der.optimal_mapping(a, b)
            regions, spans = region_scores(a, b, scored, mapping)
            speakers = speaker_scores(a, b, a_names, b_names, jer.optimal_mapping(b, a))
            for k in FIELDS:
                check(d[k], sum(z[k] for z in regions.values()))
            check(j, mean(s["jer"] for s in speakers.values()))
            old = original[method]["meetings"][i]
            assert meeting == old["meeting"]
            check(100*d["diarization error rate"], old["der"])
            check(j, old["jer"])
            check(abs(len(ref.labels())-len(hyp.labels())), old["count_error"])
            row["methods"][method] = dict(der=old["der"], jer=j, der_seconds={k:d[k] for k in FIELDS},
                                          regions=regions, speakers=speakers)
            if meeting in CASES and method in ("offset", "middle"):
                case_data[meeting]["reference"] = rr
                case_data[meeting][method] = dict(spans=spans, mapped=b.rename_labels(
                    mapping={label: a_names[mapping[label]] if label in mapping else f"unmatched-{label}"
                             for label in b.labels()}))
        rows.append(row)
    totals = {m: pooled(rows, m) for m in METHODS}
    for m in METHODS:
        for k in ("der", "jer"):
            check(totals[m][k], original[m][k])
    groups = dict.fromkeys(r["group"] for r in rows)
    results = dict(pooled=totals, primary=contrast(rows), versus_dense=contrast(rows, "dense"),
                   versus_sparse=contrast(rows, "sparse"),
                   groups={g: contrast([r for r in rows if r["group"] == g]) for g in groups},
                   leave_group={g: contrast([r for r in rows if r["group"] != g]) for g in groups},
                   leave_meeting={r["meeting"]: contrast([x for x in rows if x is not r]) for r in rows},
                   meetings=rows, hypothesis_sha256=hashes)
    out.mkdir(exist_ok=False)
    results["case_windows"] = figure(rows, case_data, out)
    (out / "diagnostics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    with (out / "speakers.csv").open("w", newline="") as f:
        records = [dict(meeting=r["meeting"], group=r["group"], method=m, speaker=s, **v)
                   for r in rows for m in METHODS for s, v in r["methods"][m]["speakers"].items()]
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    print("Verified 72 meeting/method scores and four pooled scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    main(**vars(parser.parse_args()))
