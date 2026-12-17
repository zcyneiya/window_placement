"""Prepare only the official AISHELL-4 test set for the controlled runner."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil
import tarfile

import soundfile as sf


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grouped(path, index):
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            rows[line.split()[index]].append(line)
    return rows


def main():
    p = argparse.ArgumentParser()
    for key in ("archive", "protocol", "ami", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    refs = grouped(args.protocol / "rttm", 1)
    uems = grouped(args.protocol / "all.uem", 0)
    ids = sorted(grouped(args.protocol / "wav.scp", 0))
    assert len(ids) == 20 and set(ids) == refs.keys() == uems.keys()
    old = json.loads(args.ami.read_text())
    hashes = {k: v for k, v in old["sha256"].items() if k.startswith("model/") or k == "embedding_model.bin"}
    audio = {}
    official = {}
    with tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.stem not in refs:
                continue
            if path.suffix.lower() == ".rttm":
                assert path.stem not in official, member.name
                official[path.stem] = archive.extractfile(member).read().decode()
            elif path.suffix.lower() in (".flac", ".wav"):
                assert path.stem not in audio, member.name
                source = root / "source.part"
                with source.open("wb") as dest, archive.extractfile(member) as stream:
                    shutil.copyfileobj(stream, dest)
                wav = root / (path.stem + ".wav")
                with sf.SoundFile(source) as src:
                    sr, frames, channels = src.samplerate, src.frames, src.channels
                    assert sr == 16000 and channels > 1, (member.name, sr, channels)
                    with sf.SoundFile(wav, "w", samplerate=sr, channels=1, subtype="PCM_16") as dest:
                        for block in src.blocks(blocksize=65536, dtype="float32", always_2d=True):
                            dest.write(block.mean(axis=1))
                source.unlink()
                audio[path.stem] = (wav, frames / sr, channels, member.name)
                print(f"prepared {path.stem}: {frames / sr:.3f}s, {channels} channels", flush=True)
    assert audio.keys() == official.keys() == refs.keys()
    rows = {}
    comparisons = {}
    for uri in ids:
        wav, duration, channels, member = audio[uri]
        rttm, uem = root / f"{uri}.rttm", root / f"{uri}.uem"
        packaged = [line.split() for line in official[uri].splitlines() if line.strip()]
        assert packaged and all(x[1] == uri for x in packaged), uri
        def intervals(lines):
            return sorted((x[1], round(float(x[3]), 4), round(float(x[4]), 4), x[7]) for x in lines)
        same = intervals(packaged) == intervals(line.split() for line in refs[uri])
        comparisons[uri] = same
        rttm.write_text(official[uri].strip() + "\n")
        uem.write_text("\n".join(uems[uri]) + "\n")
        for line in uems[uri]:
            _, _, start, end = line.split()
            assert 0 <= float(start) < float(end) <= duration + 0.1, (uri, line, duration)
        for path in (wav, rttm, uem):
            hashes[str(path)] = digest(path)
        rows[uri] = dict(audio=str(wav), reference=str(rttm), uem=str(uem),
                         duration=duration, group=uri.rsplit("S", 1)[0],
                         channels=channels, archive_member=member)
    (root / "manifest.json").write_text(json.dumps(dict(
        holdout=ids, rows=rows, sha256=hashes, archive_sha256=digest(args.archive),
        reference="official OpenSLR test archive RTTM", uem="DiariZen official test recipe all.uem",
        recipe_rttm_same_intervals=comparisons, downmix="arithmetic mean across channels; PCM16",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
