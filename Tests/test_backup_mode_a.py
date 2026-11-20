"""Synthetic backup/stop sequencing checks; never connects to a pod."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Scripts'))
import backup_mode_a_when_done as backup


class BackupTests(unittest.TestCase):
    def archive(self, path):
        manifest = b'{"synthetic":true}\n'
        binding = hashlib.sha256(manifest).hexdigest()
        summary = dict(complete=True, pilot=False, n_targets=633,
                       n_map_target_records=5064, recorded_trials=100190, manifest_sha256=binding)
        entries = {'Runs/stitching/mode_a/run_manifest.json': manifest,
                   'Runs/stitching/mode_a/summary.json': json.dumps(summary).encode(),
                   'licenses/NOTICE': b'test license'}
        entries.update({f'Runs/stitching/mode_a/records/map/{i}.json': b'{}' for i in range(5064)})
        with tarfile.open(path, 'w:gz') as archive:
            for name, data in entries.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return dict(pod_id='synthetic', archive='/workspace/results.tar.gz',
                    manifest_sha256=binding, sha256=backup.digest(path), bytes=path.stat().st_size)

    def test_archive_detects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.tar.gz'
            expected = self.archive(path)
            backup.validate_archive(path, expected)
            with path.open('ab') as stream:
                stream.write(b'corrupted')
            with self.assertRaises(ValueError):
                backup.validate_archive(path, expected)

    def sequence(self, root, *, corrupt=False, fail_download=False):
        archive = root / 'original.tar.gz'
        expected = self.archive(archive)
        actions = []
        class FakePod:
            def call(self, action, **kwargs):
                actions.append(action)
                if action == 'status':
                    return {'complete': True}
                if action == 'archive':
                    return expected
                if action == 'stop':
                    folder = root / 'backups' / ('mode_a_' + expected['manifest_sha256'][:12])
                    assert (folder / 'backup_verified.json').is_file()
                    backup.validate_archive(folder / 'stitch_mode_a.tar.gz', expected)
                    assert kwargs['backup_sha256'] == expected['sha256']
        def download(command, **kwargs):
            if fail_download:
                raise OSError('synthetic lost connection')
            Path(command[-1]).write_bytes(b'bad download' if corrupt else archive.read_bytes())
        args = argparse.Namespace(backups=root/'backups', key=root/'key', port=123,
                                  destination='root@example.invalid')
        with patch.object(backup.subprocess, 'run', side_effect=download):
            if corrupt or fail_download:
                with self.assertRaises((ValueError, OSError)):
                    backup.backup_and_stop(FakePod(), args)
                self.assertNotIn('stop', actions)
            else:
                backup.backup_and_stop(FakePod(), args)
                self.assertEqual(actions, ['status', 'archive', 'stop'])

    def test_stop_only_after_verified_local_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.sequence(Path(tmp))

    def test_no_stop_if_download_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.sequence(Path(tmp), corrupt=True)

    def test_no_stop_if_transfer_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.sequence(Path(tmp), fail_download=True)

    def test_remote_source_compiles(self):
        compile(backup.REMOTE_CODE, '<remote>', 'exec')

    def restore(self, environment, process=b'', exports=''):
        namespace = {}
        exec(backup.ENVIRONMENT_CODE, namespace)
        with tempfile.TemporaryDirectory() as tmp:
            process_file, export_file = Path(tmp)/'process', Path(tmp)/'exports'
            process_file.write_bytes(process)
            export_file.write_text(exports)
            namespace['restore_runpod_environment'](environment, process_file, export_file)
        return environment

    def test_recovers_pod_environment_missing_from_ssh(self):
        environment = self.restore({}, b'RUNPOD_POD_ID=pod123\0RUNPOD_API_KEY=synthetic-secret\0HF_TOKEN=do-not-load\0')
        self.assertEqual(environment, {'RUNPOD_POD_ID':'pod123', 'RUNPOD_API_KEY':'synthetic-secret'})

    def test_recovers_export_file_without_executing_shell(self):
        environment = self.restore({}, exports='export RUNPOD_POD_ID="pod123"\nexport RUNPOD_API_KEY="synthetic=a=b"\nexport HF_TOKEN="ignored"\ntouch /not-executed\n')
        self.assertEqual(environment, {'RUNPOD_POD_ID':'pod123', 'RUNPOD_API_KEY':'synthetic=a=b'})

    def test_existing_credentials_preserved(self):
        environment = self.restore({'RUNPOD_POD_ID':'pod123', 'RUNPOD_API_KEY':'current'}, b'RUNPOD_POD_ID=pod123\0RUNPOD_API_KEY=older\0')
        self.assertEqual(environment['RUNPOD_API_KEY'], 'current')

    def test_identity_disagreement_refuses_stop(self):
        with self.assertRaisesRegex(RuntimeError, 'identity sources disagree'):
            self.restore({'RUNPOD_POD_ID':'pod123'}, b'RUNPOD_POD_ID=different\0')

    def test_no_identity_still_refuses_stop(self):
        with self.assertRaisesRegex(RuntimeError, 'Pod ID missing'):
            self.restore({})


if __name__ == '__main__':
    unittest.main()
