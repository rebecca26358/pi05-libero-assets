#!/usr/bin/env python3
"""Download the frozen GitHub release, restore its layout and verify every file."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

REPO_DIR = Path(__file__).resolve().parent

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_file(path, row):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f'Missing file or unexpected symlink: {path}')
    if path.stat().st_size != row['bytes'] or file_sha(path) != row['sha256']:
        raise RuntimeError(f'Size/SHA256 mismatch: {path}')

def verify_group(dest, group):
    base = Path(dest) / group['install_subdir']
    for row in group['files']:
        verify_file(base / row['path'], row)
    return {'files': len(group['files']), 'bytes': sum(x['bytes'] for x in group['files'])}

class ConcatenatedReader(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None
    def readable(self):
        return True
    def read(self, size=-1):
        if size < 0:
            raise ValueError('Unbounded reads are disabled')
        chunks = []
        remaining = size
        while remaining:
            if self.current is None:
                try:
                    self.current = Path(next(self.paths)).open('rb')
                except StopIteration:
                    break
            block = self.current.read(remaining)
            if not block:
                self.current.close()
                self.current = None
            else:
                chunks.append(block)
                remaining -= len(block)
        return b''.join(chunks)
    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        super().close()

def extract_verified(parts, fmt, stage, group):
    expected = {group['install_subdir'] + '/' + r['path']: r for r in group['files']}
    seen = set()
    stream = ConcatenatedReader(parts)
    mode = 'r|gz' if fmt == 'tar.gz' else 'r|'
    try:
        with tarfile.open(fileobj=stream, mode=mode) as archive:
            for member in archive:
                name = member.name
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or '\\' in name:
                    raise RuntimeError(f'Unsafe archive path: {name}')
                if name not in expected or name in seen or not member.isfile():
                    raise RuntimeError(f'Unexpected, duplicate, or non-file member: {name}')
                row = expected[name]
                if member.size != row['bytes']:
                    raise RuntimeError(f'Archive member size mismatch: {name}')
                target = Path(stage).joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                source = archive.extractfile(member)
                with source, target.open('xb') as output:
                    for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
                        output.write(block)
                        h.update(block)
                if h.hexdigest() != row['sha256']:
                    raise RuntimeError(f'Archive member SHA256 mismatch: {name}')
                seen.add(name)
        if seen != set(expected):
            raise RuntimeError(f'Archive incomplete: {len(seen)} / {len(expected)} files')
    finally:
        stream.close()

def download_part(repository, tag, cache, row):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / row['name']
    if not target.exists():
        subprocess.run(['gh', 'release', 'download', tag, '--repo', repository,
                        '--pattern', row['name'], '--dir', str(cache)], check=True)
    verify_file(target, row)
    return target

def install_group(key, dest, cache, manifest, bundles, downloader=download_part):
    group = manifest['assets'][key]
    bundle = bundles['groups'][key]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / group['install_subdir']
    if target.exists():
        result = verify_group(dest, group)
        return {**result, 'status': 'already_present_and_verified'}
    parts = []
    if bundle['format'] != 'repository-file':
        for row in bundle['parts']:
            parts.append(downloader(bundles['repository'], bundles['release_tag'], cache, row))
        if bundle.get('combined_sha256'):
            h = hashlib.sha256()
            for part in parts:
                with Path(part).open('rb') as f:
                    for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                        h.update(block)
            if h.hexdigest() != bundle['combined_sha256']:
                raise RuntimeError('Combined archive SHA256 mismatch')
    with tempfile.TemporaryDirectory(prefix='.asset-stage-', dir=dest) as tmp:
        stage = Path(tmp)
        if bundle['format'] == 'repository-file':
            source = REPO_DIR / bundle['path']
            verify_file(source, bundle)
            candidate = stage / group['install_subdir'] / group['files'][0]['path']
            candidate.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, candidate)
        else:
            extract_verified(parts, bundle['format'], stage, group)
        verify_group(stage, group)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise RuntimeError(f'Target appeared during installation: {target}')
        (stage / group['install_subdir']).rename(target)
    return {**verify_group(dest, group), 'status': 'installed_and_verified'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', required=True, type=Path, help='Asset root with enough space for the download cache and restored files')
    parser.add_argument('--manifest-dir', type=Path, default=REPO_DIR, help='Directory containing ASSET_MANIFEST.json and BUNDLE_MANIFEST.json')
    parser.add_argument('--only', nargs='+', help='Asset groups from the selected manifest; defaults to all groups')
    parser.add_argument('--cache', type=Path, help='Release download cache; defaults to DEST/.release-cache')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.manifest_dir / 'ASSET_MANIFEST.json').read_text())
    bundles = json.loads((args.manifest_dir / 'BUNDLE_MANIFEST.json').read_text())
    selected = args.only if args.only is not None else list(manifest['assets'])
    unknown = set(selected) - set(manifest['assets'])
    if unknown:
        parser.error('Unknown asset groups: ' + ', '.join(sorted(unknown)))
    result = {}
    for key in selected:
        if args.verify_only:
            result[key] = {**verify_group(args.dest, manifest['assets'][key]), 'status': 'verified'}
        else:
            print(f'Preparing {key}...', flush=True)
            result[key] = install_group(key, args.dest, args.cache or args.dest / '.release-cache', manifest, bundles)
        print(json.dumps({key: result[key]}, ensure_ascii=False), flush=True)
    print(json.dumps({'complete': True, 'asset_root': str(args.dest.resolve()), 'groups': result}, indent=2))

if __name__ == '__main__':
    main()
