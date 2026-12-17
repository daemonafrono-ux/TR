"""Download the Rieth 2017 TEP RData files with official Harvard Dataverse MD5 checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

from common import ROOT, sha256, write_json

RAW = ROOT / 'data/raw/tep_raw'
DOI = 'doi:10.7910/DVN/6C3JR1'
API = 'https://dataverse.harvard.edu/api'
METADATA = f'{API}/datasets/:persistentId/?persistentId={DOI}'
FILES = {
    'TEP_FaultFree_Training.RData': (3031241, 24678017, 'ec126484534331f85001d8c4ebce6d17'),
    'TEP_FaultFree_Testing.RData': (3031240, 47327663, '38ad9810fc871026157086ae2c2f0ee9'),
    'TEP_Faulty_Training.RData': (3031242, 494063194, 'c5f594d54c47e620ff877feb58407fda'),
    'TEP_Faulty_Testing.RData': (3031243, 836882037, '556bdb64c83021bc0c5f92e427753565'),
}
BLOCK = 8 * 1024 * 1024


def check_file(path, name):
    _, length, checksum = FILES[name]
    with path.open('rb') as f:
        md5 = hashlib.file_digest(f, 'md5').hexdigest()
    if path.stat().st_size != length or md5 != checksum:
        raise ValueError(f'Unexpected length or MD5 for {path}')
    return sha256(path)


def download(raw_dir=RAW, workers=8):
    import requests
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata = raw_dir / 'dataverse.json'
    if not metadata.exists():
        response = requests.get(METADATA, timeout=45)
        response.raise_for_status()
        write_json(metadata, response.json())
    v = json.loads(metadata.read_text())['data']['latestVersion']
    info = {d['filename']: (d['id'], d['filesize'], d['md5'])
            for row in v['files'] for d in [row['dataFile']]}
    if v['datasetPersistentId'] != DOI or info != FILES:
        raise ValueError('Check Harvard Dataverse release before using new files')

    def get_part(args):
        url, start, end, size, path = args
        if path.exists() and path.stat().st_size == end - start + 1:
            return
        for attempt in range(6):
            try:
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                                  stream=True, timeout=(25, 90)) as r:
                    r.raise_for_status()
                    if r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Incomplete HTTP range')
                    tmp = path.with_suffix('.partial')
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(256*1024):
                            f.write(chunk)
                    if tmp.stat().st_size != end - start + 1:
                        raise ValueError('Truncated block')
                    tmp.replace(path)
                    return
            except (requests.RequestException, ValueError) as exc:
                print(f'Retrying bytes {start}..{end} ({type(exc).__name__})', flush=True)
                if attempt == 5:
                    raise RuntimeError(f'Download interrupted at {start}. Rerun to resume.') from None
                time.sleep(2 ** attempt)

    hashes = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, (file_id, size, md5) in FILES.items():
            path = raw_dir / name
            if not path.exists():
                folder = raw_dir / ('.' + name + '.parts')
                folder.mkdir(exist_ok=True)
                url = f'{API}/access/datafile/{file_id}'
                with requests.get(url, stream=True, allow_redirects=False, timeout=40) as response:
                    response.raise_for_status()
                    target = response.headers.get('Location', url)
                parts = [(target, i, min(i + BLOCK, size) - 1, size, folder / str(i))
                         for i in range(0, size, BLOCK)]
                for n, _ in enumerate(pool.map(get_part, parts), 1):
                    print(name, n, '/', len(parts), flush=True)
                assembled = folder / 'assembled'
                with assembled.open('wb') as out:
                    for *_, part in parts:
                        with part.open('rb') as f:
                            shutil.copyfileobj(f, out)
                hashes[name] = check_file(assembled, name)
                assembled.replace(path)
                for *_, part in parts:
                    part.unlink()
                folder.rmdir()
            else:
                hashes[name] = check_file(path, name)
            print('Verified', name, md5, flush=True)
    write_json(raw_dir / 'sha256.json', hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=RAW)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    download(args.raw_dir, args.workers)
