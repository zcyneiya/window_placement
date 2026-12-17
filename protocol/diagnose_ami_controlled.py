"""Rescore the matched-window 40% AMI experiment without running inference."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

from diagnose_ami_layout import (FIELDS, check, contrast, figure, pooled,
                                 region_scores, renamed, speaker_scores)


def main(root, manifest, protocol, out):
    manifest = json.loads(manifest.read_text())
    summary = json.loads((root / "summary.json").read_text())
    methods = {"offset": "o40", "middle": "u40"}
    rows, case_data, hashes = [], defaultdict(dict), {}
    expected = {k: {r["uri"]: r for r in v["meetings"]} for k, v in summary.items()}
    assert len(manifest["holdout"]) == 18
    for uri in manifest["holdout"]:
        info = manifest["rows"][uri]
        inputs = {}
        for key in ("reference", "uem"):
            source = info[key]
            path = protocol / source.split("/protocol/", 1)[1]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][source], path
            inputs[key] = path
        ref = load_rttm(inputs["reference"])[uri]
        uem = load_uem(inputs["uem"])[uri]
        row = dict(meeting=uri, group=info["group"], methods={})
        for method, tag in methods.items():
            path = root / uri / f"{tag}_0.rttm"
            raw = path.read_bytes()
            assert all(raw == (path.parent / f"{tag}_{i}.rttm").read_bytes() for i in (1, 2))
            hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
            hyp = load_rttm(path)[uri]
            der = DiarizationErrorRate(collar=0, skip_overlap=False)
            jer = JaccardErrorRate(collar=0, skip_overlap=False)
            d = der(ref, hyp, uem=uem, detailed=True)
            j = 100 * jer(ref, hyp, uem=uem)
            rr, hh, scored = der.uemify(ref, hyp, uem=uem, collar=0, skip_overlap=False, returns_uem=True)
            a, a_names = renamed(rr, "string")
            b, b_names = renamed(hh, "int")
            mapping = der.optimal_mapping(a, b)
            regions, spans = region_scores(a, b, scored, mapping)
            speakers = speaker_scores(a, b, a_names, b_names, jer.optimal_mapping(b, a))
            for k in FIELDS:
                check(d[k], sum(r[k] for r in regions.values()))
            check(j, sum(s["jer"] for s in speakers.values()) / len(speakers))
            old = expected[tag][uri]
            check(100 * d["diarization error rate"], old["der"])
            check(j, old["jer"])
            row["methods"][method] = dict(der=old["der"], jer=j,
                                          der_seconds={k: d[k] for k in FIELDS},
                                          regions=regions, speakers=speakers)
            case_data[uri]["reference"] = rr
            case_data[uri][method] = dict(spans=spans, mapped=b.rename_labels(
                mapping={k: a_names[mapping[k]] if k in mapping else f"unmatched-{k}" for k in b.labels()}))
        assert set(row["methods"]["middle"]["speakers"]) == set(row["methods"]["offset"]["speakers"])
        rows.append(row)

    totals = {m: pooled(rows, m) for m in methods}
    for m, tag in methods.items():
        for k in ("der", "jer"):
            check(totals[m][k], summary[tag][k])
    groups = dict.fromkeys(r["group"] for r in rows)
    results = dict(pooled=totals, primary=contrast(rows),
                   leave_group={g: contrast([r for r in rows if r["group"] != g]) for g in groups},
                   leave_meeting={r["meeting"]: contrast([x for x in rows if x is not r]) for r in rows},
                   meetings=rows, hypothesis_sha256=hashes)

    def delta(row):
        return row["methods"]["offset"]["jer"] - row["methods"]["middle"]["jer"]

    best, worst = max(rows, key=delta), min(rows, key=delta)
    assert delta(best) > 0 > delta(worst)
    out.mkdir(exist_ok=False)
    results["case_windows"] = figure(rows, case_data, out, cases={best["meeting"]: 1, worst["meeting"]: -1})
    (out / "diagnostics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with (out / "speakers.csv").open("w", newline="") as f:
        records = [dict(meeting=r["meeting"], group=r["group"], method=m, speaker=s, **v)
                   for r in rows for m in methods for s, v in r["methods"][m]["speakers"].items()]
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    print("Verified 36 meeting/layout scores and all four pooled scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "manifest", "protocol", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
