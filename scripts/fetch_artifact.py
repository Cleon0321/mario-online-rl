"""Fetch one archived Mario model or MP4 with an authenticated GitHub CLI."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

ARCHIVE = Path(__file__).resolve().parents[1] / 'results/archive'
REPO = 'Cleon0321/mario-online-rl'
TAG = 'mario-r6-archive'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch(name, folder):
    hashes = dict(line.split('  ', 1)[::-1] for line in
                  (ARCHIVE / 'SHA256SUMS.txt').read_text().splitlines())
    if name not in hashes or Path(name).name != name:
        raise ValueError(name)
    target = folder / name
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            subprocess.run(['gh', 'release', 'download', TAG, '-R', REPO,
                            '-p', name, '-D', tmp], check=True)
            part = Path(tmp) / name
            if digest(part) != hashes[name]:
                raise SystemExit('下载校验失败 ' + name)
            part.rename(target)
    elif digest(target) != hashes[name]:
        raise SystemExit('已有文件与清单不符，请另选目录 ' + str(target))
    return target


def select(rows, suffix):
    matches = [r for r in rows if ('/' + r['path']).endswith('/' + suffix.strip('/'))]
    if len(matches) != 1:
        raise SystemExit(f'匹配 {len(matches)} 项，请核对目录和文件名')
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-D', '--directory', type=Path, default=Path('dist/archive-downloads'))
    kinds = parser.add_subparsers(dest='kind', required=True)
    model = kinds.add_parser('model')
    model.add_argument('batch')
    model.add_argument('run', help='Unique run name or trailing path within the batch')
    model.add_argument('--label', choices=['last', 'best', 'matched'], default='last')
    video = kinds.add_parser('video')
    video.add_argument('path', help='Unique suffix of an MP4 path in videos-index.csv.gz')
    args = parser.parse_args()
    folder = args.directory
    folder.mkdir(parents=True, exist_ok=True)
    if args.kind == 'video':
        index = fetch('videos-index.csv.gz', folder)
        with gzip.open(index, 'rt', encoding='utf-8') as stream:
            row = select(csv.DictReader(stream), args.path)
    else:
        with (ARCHIVE / 'models.csv').open(encoding='utf-8') as stream:
            rows = [r for r in csv.DictReader(stream) if r['batch'] == args.batch
                    and r['label'] == args.label and
                    ('/' + r['run']).endswith('/' + args.run.strip('/'))]
        if len(rows) != 1:
            raise SystemExit(f'匹配 {len(rows)} 项，请核对 models.csv')
        row = rows[0]
    source = fetch(row['asset'], folder)
    path = Path(row['path'])
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(path)
    with zipfile.ZipFile(source) as archive:
        data = archive.read(row['path'])
    if len(data) != int(row['bytes']) or hashlib.sha256(data).hexdigest() != row['sha256']:
        raise SystemExit('包内文件校验失败')
    output = folder / path
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if digest(output) != row['sha256']:
            raise SystemExit('保留已有文件，请另选目录 ' + str(output))
    else:
        with output.open('xb') as stream:
            stream.write(data)
    print(output)


if __name__ == '__main__':
    main()
