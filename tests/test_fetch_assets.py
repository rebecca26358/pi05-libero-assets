import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_assets as fetch

class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.dest = self.base / 'dest'
        self.dest.mkdir()
        self.contents = {'model.safetensors': b'frozen-model-contents' * 37,
                         'physical-intelligence/libero/norm_stats.json': b'{"norm":1}'}
        self.group = {'install_subdir': 'models/Q0', 'files': [
            {'path': p, 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
            for p, b in self.contents.items()]}
    def tearDown(self):
        self.tmp.cleanup()
    def archive(self, members=None, gz=False):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode='w:gz' if gz else 'w') as tf:
            for name, b in members or [('models/Q0/' + p, b) for p, b in self.contents.items()]:
                row = tarfile.TarInfo(name); row.size = len(b); tf.addfile(row, io.BytesIO(b))
        data = out.getvalue()
        if gz:
            p = self.base / 'data.gz'; p.write_bytes(data); return [p], data
        parts = []
        for i, start in enumerate(range(0, len(data), 137)):
            p = self.base / f'part-{i:03d}'; p.write_bytes(data[start:start+137]); parts.append(p)
        return parts, data
    def config(self, parts, data, fmt='tar-split'):
        bundle = {'format': fmt, 'parts': [
            {'name': p.name, 'bytes': p.stat().st_size, 'sha256': fetch.file_sha(p)} for p in parts]}
        if fmt == 'tar-split': bundle['combined_sha256'] = hashlib.sha256(data).hexdigest()
        return {'assets': {'model': self.group}}, {'repository': 'test/private', 'release_tag': 'v1', 'groups': {'model': bundle}}
    def get_part(self, repository, tag, cache, row):
        path = self.base / row['name']; fetch.verify_file(path, row); return path
    def test_split_restore_and_idempotent_verify(self):
        parts,data=self.archive(); manifest,bundles=self.config(parts,data)
        one=fetch.install_group('model',self.dest,self.base,manifest,bundles,self.get_part)
        self.assertEqual(one['status'],'installed_and_verified')
        two=fetch.install_group('model',self.dest,self.base,manifest,bundles,self.get_part)
        self.assertEqual(two['status'],'already_present_and_verified')
    def test_gzip_restore(self):
        parts,data=self.archive(gz=True); manifest,bundles=self.config(parts,data,'tar.gz')
        fetch.install_group('model',self.dest,self.base,manifest,bundles,self.get_part)
        self.assertEqual(fetch.verify_group(self.dest,self.group)['files'],2)
    def test_corrupt_part_rejected_before_install(self):
        parts,data=self.archive(); manifest,bundles=self.config(parts,data);parts[0].write_bytes(b'bad')
        with self.assertRaises(RuntimeError):fetch.install_group('model',self.dest,self.base,manifest,bundles,self.get_part)
        self.assertFalse((self.dest/'models/Q0').exists())
    def test_corrupt_existing_target_preserved(self):
        parts,data=self.archive(); manifest,bundles=self.config(parts,data)
        target=self.dest/'models/Q0';target.mkdir(parents=True);(target/'model.safetensors').write_bytes(b'keep-me')
        with self.assertRaises(RuntimeError):fetch.install_group('model',self.dest,self.base,manifest,bundles,self.get_part)
        self.assertEqual((target/'model.safetensors').read_bytes(),b'keep-me')
    def test_unsafe_path_rejected(self):
        parts,_=self.archive([('../escape',b'bad')])
        with self.assertRaises(RuntimeError):fetch.extract_verified(parts,'tar-split',self.dest,self.group)
        self.assertFalse((self.base/'escape').exists())
    def test_duplicate_archive_member_rejected(self):
        name='models/Q0/model.safetensors';b=self.contents['model.safetensors'];parts,_=self.archive([(name,b),(name,b)])
        with self.assertRaises(RuntimeError):fetch.extract_verified(parts,'tar-split',self.dest,self.group)
    def test_incomplete_archive_rejected(self):
        name='models/Q0/model.safetensors';b=self.contents['model.safetensors'];parts,_=self.archive([(name,b)])
        with self.assertRaises(RuntimeError):fetch.extract_verified(parts,'tar-split',self.dest,self.group)
    def test_tokenizer_from_repository(self):
        old=fetch.REPO_DIR;fetch.REPO_DIR=self.base
        try:
            b=b'fixed-tokenizer'; p=self.base/'tokenizer.model';p.write_bytes(b)
            row={'path':'paligemma_tokenizer.model','bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
            manifest={'assets':{'tokenizer':{'install_subdir':'openpi/big_vision','files':[row]}}}
            bundles={'groups':{'tokenizer':{'format':'repository-file','path':'tokenizer.model',**{k:row[k] for k in ['bytes','sha256']}}}}
            fetch.install_group('tokenizer',self.dest,self.base,manifest,bundles)
            self.assertEqual((self.dest/'openpi/big_vision/paligemma_tokenizer.model').read_bytes(),b)
        finally:fetch.REPO_DIR=old
    def test_checkpoint_manifest_cli_verify(self):
        from contextlib import redirect_stdout
        from unittest.mock import patch
        manifest_dir = self.base / 'experiment'
        manifest_dir.mkdir()
        (manifest_dir / 'ASSET_MANIFEST.json').write_text(json.dumps({'assets': {'checkpoint400': self.group}}))
        (manifest_dir / 'BUNDLE_MANIFEST.json').write_text(json.dumps({'groups': {}}))
        for name, data in self.contents.items():
            target = self.dest / self.group['install_subdir'] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        output = io.StringIO()
        argv = ['fetch_assets.py', '--dest', str(self.dest), '--manifest-dir', str(manifest_dir), '--only', 'checkpoint400', '--verify-only']
        with patch.object(sys, 'argv', argv), redirect_stdout(output):
            fetch.main()
        self.assertIn('"checkpoint400"', output.getvalue())
        self.assertIn('"complete": true', output.getvalue())
    def test_unknown_manifest_group_rejected(self):
        from contextlib import redirect_stderr
        from unittest.mock import patch
        manifest_dir = self.base / 'experiment'
        manifest_dir.mkdir()
        (manifest_dir / 'ASSET_MANIFEST.json').write_text(json.dumps({'assets': {'checkpoint400': self.group}}))
        (manifest_dir / 'BUNDLE_MANIFEST.json').write_text('{}')
        argv = ['fetch_assets.py', '--dest', str(self.dest), '--manifest-dir', str(manifest_dir), '--only', 'model']
        with patch.object(sys, 'argv', argv), patch.object(fetch, 'install_group') as install, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                fetch.main()
        self.assertEqual(raised.exception.code, 2)
        install.assert_not_called()
if __name__=='__main__':unittest.main(verbosity=2)
