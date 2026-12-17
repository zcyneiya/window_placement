#!/usr/bin/env python3
"""Run matched DiPCo eval window layouts with the locked DiariZen pipeline."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

import run_layout_validation as core
import run_layout_paired as original


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path('<REMOTE_ROOT>/autodl-tmp/dipco_eval_20261201')
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    out = root / 'results'
    out.mkdir(parents=True, exist_ok=True)
    methods = ['sparse', 'o40', 'u40', 'dense']
    pipe = original.make_pipeline(.2)
    sources = [Path(__import__('inspect').getfile(core.Inference)),
               Path(__import__('inspect').getfile(pipe.__class__)),
               Path(__import__('inspect').getfile(pipe._audio.__class__)),
               Path(__import__('inspect').getfile(pipe.clustering.__class__))]
    (out / 'sources.json').write_text(json.dumps({str(p): digest(p) for p in sources}, indent=2) + '\n')
    config = {'dataset': 'DiPCo', 'split': 'eval five-session single-channel', 'channel': 'CH1', 'devices': manifest['devices'], 'methods': methods,
              'repeats': 3, 'window_seconds': 16, 'sparse_stride_seconds': 3.2,
              'dense_stride_seconds': 1.6, 'supplementation_ratio': 0.4,
              'metric_collar_seconds': 0, 'skip_overlap': False,
              'manifest_sha256': digest(manifest_path),
              'runner_sha256': digest(__file__), 'core_sha256': digest(core.__file__)}
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    rows = manifest['rows']
    warmed = set()
    for i, uri in enumerate(manifest['sessions']):
        row = rows[uri]
        for path, expected in row['sha256'].items():
            if digest(path) != expected:
                raise RuntimeError(f'input hash mismatch: {path}')
        folder = out / uri
        folder.mkdir(exist_ok=True)
        for repeat in range(3):
            n = (i + repeat) % len(methods)
            order = methods[n:] + methods[:n]
            if ((i + repeat) // len(methods)) % 2:
                order.reverse()
            for method in order:
                stem = folder / f'{method}_{repeat}'
                if stem.with_suffix('.json').exists() and stem.with_suffix('.rttm').exists():
                    continue
                gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                               '--format=csv,noheader'], text=True).strip()
                if method not in warmed:
                    core.run(pipe, row['audio'], uri, method)
                    warmed.add(method)
                ann, info, _ = core.run(pipe, row['audio'], uri, method)
                stem.with_suffix('.rttm').write_text(ann.to_rttm())
                stem.with_suffix('.json').write_text(json.dumps(dict(info, gpu_before=gpu, order=order)) + '\n')
                print(uri, method, repeat, round(info['seconds'], 3),
                      len(info['starts_samples']), 'GPU', gpu, flush=True)

    summaries = {}
    total_duration = sum(rows[u]['duration'] for u in manifest['sessions'])
    for method in methods:
        der = DiarizationErrorRate(collar=0, skip_overlap=False)
        jer = JaccardErrorRate(collar=0, skip_overlap=False)
        per_session = []
        group_values = {}
        for uri in manifest['sessions']:
            row = rows[uri]
            folder = out / uri
            records = [json.loads((folder / f'{method}_{r}.json').read_text()) for r in range(3)]
            texts = [(folder / f'{method}_{r}.rttm').read_bytes() for r in range(3)]
            if len(set(texts)) != 1:
                raise RuntimeError(f'non-deterministic RTTM: {uri}/{method}')
            ref = load_rttm(row['reference'])[uri]
            uem = load_uem(row['uem'])[uri]
            hyp = load_rttm(folder / f'{method}_0.rttm').get(uri)
            if hyp is None:
                from pyannote.core import Annotation
                hyp = Annotation(uri=uri)
            d, j = 100 * der(ref, hyp, uem=uem), 100 * jer(ref, hyp, uem=uem)
            seconds = median(x['seconds'] for x in records)
            per_session.append(dict(uri=uri, group=row['group'], der=d, jer=j,
                                    count_error=len(hyp.labels())-len(ref.labels()),
                                    windows=len(records[0]['starts_samples']),
                                    embeddings=records[0]['valid_embeddings'], seconds=seconds,
                                    stable_rttm=True))
            group_values.setdefault(row['group'], []).append(dict(der=d, jer=j))
        pooled_der = DiarizationErrorRate(collar=0, skip_overlap=False)
        pooled_jer = JaccardErrorRate(collar=0, skip_overlap=False)
        for uri in manifest['sessions']:
            row = rows[uri]
            pooled_der(row and load_rttm(row['reference'])[uri],
                       load_rttm(out / uri / f'{method}_0.rttm').get(uri),
                       uem=load_uem(row['uem'])[uri])
            pooled_jer(load_rttm(row['reference'])[uri],
                       load_rttm(out / uri / f'{method}_0.rttm').get(uri),
                       uem=load_uem(row['uem'])[uri])
        summaries[method] = dict(der=100*abs(pooled_der), jer=100*abs(pooled_jer),
                                 seconds=sum(x['seconds'] for x in per_session),
                                 rtf=sum(x['seconds'] for x in per_session)/total_duration,
                                 windows=sum(x['windows'] for x in per_session),
                                 groups={g: dict(meetings=len(v), der_mean=sum(x['der'] for x in v)/len(v),
                                                 jer_mean=sum(x['jer'] for x in v)/len(v))
                                         for g, v in group_values.items()},
                                 sessions=per_session)
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    print('SUMMARY', json.dumps({k: {a: v for a, v in s.items() if a not in ('sessions', 'groups')}
                                for k, s in summaries.items()}, sort_keys=True), flush=True)
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
