#!/usr/bin/env python3
"""Fetch one fixed DiPCo far-field channel and convert its JSON reference to RTTM."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

ROOT = Path('<REMOTE_ROOT>/autodl-tmp/dipco_eval_20261201')
BASE = 'https://hf-mirror.com/datasets/huckiyang/DiPCo/resolve/main'
SESSIONS = ['S01', 'S03', 'S06', 'S07', 'S08']
SHARED = {'S06': 'P21-P24', 'S07': 'P21-P24'}
DEVICES = {'S01': 'U01', 'S03': 'U04', 'S06': 'U04', 'S07': 'U01', 'S08': 'U01'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size < 100:
        tmp = path.with_suffix(path.suffix + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '5', '--retry-delay', '2', '-C', '-', url,
                        '-o', str(tmp)], check=True, stdout=subprocess.DEVNULL)
        tmp.replace(path)


def to_seconds(value):
    h, m, s = value.split(':')
    return 3600 * int(h) + 60 * int(m) + float(s)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    downloads = []
    for session in SESSIONS:
        for folder, name in [('audio', f'{session}_{DEVICES[session]}.CH1.wav'), ('json', f'{session}.json')]:
            downloads.append((f'{BASE}/' + ('audio/eval/' if folder == 'audio' else 'transcriptions/eval/') + name,
                              ROOT / folder / name))
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(lambda item: download(*item), downloads))
    print('downloads complete', flush=True)
    rows = {}
    for session in SESSIONS:
        uri = session
        audio = ROOT / 'audio' / f'{session}_{DEVICES[session]}.CH1.wav'
        js = ROOT / 'json' / f'{session}.json'
        ref = ROOT / 'reference' / f'{session}.rttm'
        uem = ROOT / 'reference' / f'{session}.uem'
        with sf.SoundFile(audio) as f:
            duration, sr, channels = len(f) / f.samplerate, f.samplerate, f.channels
        if sr != 16000 or channels != 1:
            raise ValueError((audio, sr, channels))
        items = json.loads(js.read_text())
        lines = []
        for item in items:
            device = DEVICES[session]
            start = to_seconds(item['start_time'][device])
            end = to_seconds(item['end_time'][device])
            if end <= start:
                continue
            speaker = item['speaker_id']
            lines.append(f'SPEAKER {uri} 1 {start:.3f} {end-start:.3f} <NA> <NA> {speaker} <NA> <NA>')
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text('\n'.join(lines) + '\n')
        uem.write_text(f'{uri} 1 0.000 {duration:.3f}\n')
        participants = sorted({x['speaker_id'] for x in items})
        group = SHARED.get(session, session)
        rows[uri] = dict(audio=str(audio), json=str(js), reference=str(ref), uem=str(uem),
                         duration=duration, sample_rate=sr, channels=channels,
                         utterances=len(lines), speakers=participants, group=group,
                         sha256={str(p): sha(p) for p in (audio, js, ref, uem)})
        print(session, 'duration', round(duration, 3), 'utterances', len(lines), 'speakers', participants,
              'group', group, flush=True)
    manifest = {'dataset': 'DiPCo', 'split': 'eval', 'channel': 'CH1', 'devices': DEVICES, 'sessions': SESSIONS,
                'speaker_groups': SHARED, 'rows': rows}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('manifest', ROOT / 'manifest.json', flush=True)


if __name__ == '__main__':
    main()
