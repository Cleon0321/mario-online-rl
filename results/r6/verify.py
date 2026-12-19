"""Recalculate the four R6 result tables from the extracted CSV bundle."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter

base = Path(__file__).resolve().parent


def verify():
    if not (base / 'episodes.csv').is_file():
        raise SystemExit('请解压 R6-analysis.zip 后在解压目录运行 python3 verify.py')
    from scripts import analyze_r6

    audit = json.loads((base / 'audit.json').read_text())
    if hashlib.sha256((base / 'plan.json').read_bytes()).hexdigest() != audit['plan_sha256']:
        raise ValueError('plan.json 摘要不匹配')
    with (base / 'episodes.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if Counter(x['label'] for x in rows) != {k:audit[k] for k in ('last','best','matched')}:
        raise ValueError('评估局数不匹配')
    for row in rows:
        for k in ('win', 'x', 'seed', 'offset', 'noop'):
            row[k] = int(row[k])
    with TemporaryDirectory() as folder:
        analyze_r6.out = Path(folder)
        analyze_r6.summarize(rows)
        for name in ('models.csv','levels.csv','distance.csv','effects.csv'):
            if (base / name).read_bytes() != (Path(folder) / name).read_bytes():
                raise ValueError(name+' 与逐局复算结果不符')
    print(f"已复算 {len(rows):,} 局，模型、分关、距离与消融四张表均一致。")


if __name__ == '__main__':
    verify()
