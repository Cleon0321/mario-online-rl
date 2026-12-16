"""Install a pinned, verified pip wheel only inside this project's venv."""
import hashlib
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from urllib.request import urlopen

URL = ('https://files.pythonhosted.org/packages/b7/3f/'
       '945ef7ab14dc4f9d7f40288d2df998d1837ee0888ec3659c813487572faa/pip-25.2-py3-none-any.whl')
SHA = '6d67a2b4e7f14d8b31b8b52648866fa717f45a1eb70e83002f4331d07e953717'


def main():
    folder = Path(__file__).resolve().parents[1] / '.gate2b-env'
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != folder.resolve():
        raise SystemExit('只允许在项目的 .gate2b-env 内安装 pip')
    with tempfile.TemporaryDirectory() as tmp:
        wheel = Path(tmp) / URL.split('/')[-1]
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise SystemExit('pip 文件校验失败，已停止安装')
        wheel.write_bytes(data)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                        '--ignore-installed', str(wheel)], env=dict(os.environ, PYTHONPATH=str(wheel)), check=True)


if __name__ == '__main__':
    main()
