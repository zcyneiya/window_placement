#!/usr/bin/env python3
from pathlib import Path
import csv, hashlib
root=Path(__file__).resolve().parents[1]
checks=[('ami_dev_40_meeting_metrics.csv',root/'outputs/ami_dev_40'),
        ('ami_test_meeting_metrics.csv',root/'outputs/ami_test'),
        ('dipco_meeting_metrics.csv',root/'outputs/dipco')]
counts={}
for table,base in checks:
    rows=list(csv.DictReader((root/'tables'/table).open()))
    counts[table]=len(rows)
    for r in rows:
        layout=r['layout']; uri=r['meeting_id']
        for i in range(3):
            expected=r.get(f'rttm_sha256_run{i}')
            if not expected: continue
            p=base/uri/f'{layout}_{i}.rttm'
            got=hashlib.sha256(p.read_bytes()).hexdigest()
            if got != expected: raise SystemExit(f'RTTM hash mismatch: {p}')
expected={'ami_dev_40_meeting_metrics.csv':36,'ami_test_meeting_metrics.csv':64,
          'dipco_meeting_metrics.csv':20}
for table,n in expected.items():
    if counts[table]!=n: raise SystemExit(f'{table}: expected {n}, got {counts[table]}')
for table in ['aishell4_meeting_metrics.csv']:
    n=sum(1 for _ in csv.DictReader((root/'tables'/table).open()))
    counts[table]=n
    if n!=80: raise SystemExit(f'{table}: expected 80, got {n}')
print('rows:',counts)
print('AMI and DiPCo RTTM hashes verified against packaged files.')
