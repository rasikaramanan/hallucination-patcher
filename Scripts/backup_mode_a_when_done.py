"""Run on the laptop: verify/download completed Mode A results, then stop the pod.

Uses Python's standard library plus the laptop's ssh/scp. No pod API key is
copied to the laptop. Does not edit any experiment source or running output.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_CODE = r'''
import os, pathlib, shlex
def restore_runpod_environment(environ, process_file, export_file):
    # sshd sessions may omit Docker's injected environment. Read only these
    # required values, without sourcing shell code or printing any credentials.
    allowed = {'RUNPOD_POD_ID', 'RUNPOD_API_KEY'}
    sources = [dict(environ)]
    try:
        values = {}
        for entry in process_file.read_bytes().split(b'\0'):
            key, separator, value = entry.partition(b'=')
            if separator and key.decode('utf-8', errors='replace') in allowed:
                values[key.decode()] = value.decode('utf-8')
        sources.append(values)
    except OSError:
        pass
    try:
        values = {}
        for line in export_file.read_text().splitlines():
            line = line.strip()
            if line.startswith('export '):
                line = line[7:].lstrip()
            key, separator, value = line.partition('=')
            if separator and key in allowed:
                parts = shlex.split(value, comments=True)
                if len(parts) == 1:
                    values[key] = parts[0]
        sources.append(values)
    except OSError:
        pass
    identities = {source['RUNPOD_POD_ID'] for source in sources if source.get('RUNPOD_POD_ID')}
    if len(identities) > 1:
        raise RuntimeError('Pod identity sources disagree; refusing automatic stop')
    for source in sources:
        for key in allowed:
            if not environ.get(key) and source.get(key):
                environ[key] = source[key]
    if not environ.get('RUNPOD_POD_ID'):
        raise RuntimeError('Pod ID missing from SSH, /proc/1/environ, and /etc/rp_environment; check RUNPOD_POD_ID in an interactive pod shell')
'''

REMOTE_CODE = ENVIRONMENT_CODE + r'''
import hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile
request = json.load(sys.stdin)
root = pathlib.Path(request['project'])
restore_runpod_environment(os.environ, pathlib.Path('/proc/1/environ'), pathlib.Path('/etc/rp_environment'))
pod = os.environ.get('RUNPOD_POD_ID', '')
assert pod, 'RUNPOD_POD_ID is unavailable; cannot identify this pod safely'
assert root.is_dir(), 'Project folder does not exist'
assert not request.get('pod_id') or request['pod_id'] == pod, 'Pod identity changed'
action = request['action']
def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
def stop_args():
    executable = shutil.which('runpodctl')
    assert executable, 'runpodctl is not installed; automatic stop is unavailable'
    variants = ([executable, 'pod', 'stop'], [executable, 'stop', 'pod'])
    available = []
    for command in variants:
        check = subprocess.run(command + ['--help'], capture_output=True, text=True)
        if check.returncode == 0 and 'stop' in (check.stdout + check.stderr).lower():
            available.append(command + [pod])
    assert available, 'No supported runpodctl stop command found'
    return available
if action == 'status':
    stop_args()
    path = root / 'Runs/stitching/mode_a/summary.json'
    summary = json.loads(path.read_text()) if path.exists() else None
    if summary is not None:
        assert summary.get('complete') is True, 'Summary exists but is incomplete'
        assert summary.get('mode') == 'A' and summary.get('pilot') is False, 'Not the full Mode A run'
        assert summary.get('include_secondary') is False, 'Unexpected optional population'
        assert (summary['n_targets'], summary['n_map_target_records'], summary['recorded_trials']) == (633, 5064, 100190), 'Unexpected experiment counts'
    print(json.dumps({'pod_id': pod, 'complete': summary is not None}))
elif action == 'archive':
    env = dict(os.environ, HF_HOME='/workspace/hf')
    subprocess.run([sys.executable, '-I', 'Scripts/stitch.py', '--verify-only'], cwd=root, env=env, check=True, stdout=sys.stderr)
    run = root / 'Runs/stitching/mode_a'
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['complete'] and not summary['pilot'] and not summary['include_secondary']
    binding = digest(run / 'run_manifest.json')
    assert summary['manifest_sha256'] == binding
    archive = pathlib.Path('/workspace') / ('stitch_mode_a_' + binding[:12] + '.tar.gz')
    temporary = archive.with_suffix(archive.suffix + '.partial')
    assert (root / 'licenses').is_dir(), 'License notices are missing'
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as output:
        output.add(run, arcname='Runs/stitching/mode_a')
        output.add(root / 'licenses', arcname='licenses')
    os.replace(temporary, archive)
    print(json.dumps({'pod_id': pod, 'archive': str(archive), 'sha256': digest(archive), 'bytes': archive.stat().st_size, 'manifest_sha256': binding}))
elif action == 'stop':
    # This branch is called only after the laptop has verified its own backup.
    assert request.get('backup_sha256') and len(request['backup_sha256']) == 64
    print('REQUESTING_POD_STOP ' + pod, flush=True)
    for command in stop_args():
        result = subprocess.run(command)
        if result.returncode == 0:
            print('POD_STOP_ACCEPTED', flush=True)
            break
    else:
        raise RuntimeError('runpodctl rejected the stop request; stop manually in the console')
else:
    raise ValueError('Unknown action')
'''


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_archive(path, expected):
    """Read the entire gzip/tar without extracting over local finished outputs."""
    if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
        raise ValueError('Downloaded archive size/SHA256 differs; pod will remain running')
    summary = manifest = None
    records = 0
    license_files = 0
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or member.issym() or member.islnk():
                raise ValueError('Unsafe archive member')
            if not (member.name == 'licenses' or member.name.startswith('licenses/')
                    or member.name == 'Runs/stitching/mode_a'
                    or member.name.startswith('Runs/stitching/mode_a/')):
                raise ValueError('Unexpected archive contents')
            if not member.isfile():
                continue
            stream = archive.extractfile(member)
            data = bytearray() if member.name.endswith(('/summary.json', '/run_manifest.json')) else None
            while True:
                block = stream.read(8 * 1024 * 1024)
                if not block:
                    break
                if data is not None:
                    data.extend(block)
            if member.name == 'Runs/stitching/mode_a/summary.json':
                summary = json.loads(data)
            elif member.name == 'Runs/stitching/mode_a/run_manifest.json':
                manifest = hashlib.sha256(data).hexdigest()
            elif member.name.startswith('Runs/stitching/mode_a/records/') and member.name.endswith('.json'):
                records += 1
            if member.name.startswith('licenses/'):
                license_files += 1
    if not summary or not summary.get('complete') or summary.get('pilot') is not False:
        raise ValueError('Backup does not contain a completed main run')
    if not (records == summary['n_map_target_records'] == 5064
            and summary['recorded_trials'] == 100190 and summary['n_targets'] == 633
            and manifest == summary['manifest_sha256'] == expected['manifest_sha256']
            and license_files):
        raise ValueError('Backup contents do not match the verified full run')


class Pod:
    def __init__(self, args):
        self.args = args
        self.pod_id = None

    def call(self, action, **extra):
        request = dict(action=action, project=self.args.project, pod_id=self.pod_id, **extra)
        # The remote shell sees fixed/quoted code only; parameters travel via stdin.
        command = '/workspace/venv/bin/python -c ' + shlex.quote(REMOTE_CODE)
        result = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
             '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
             '-i', str(self.args.key), '-p', str(self.args.port), self.args.destination, command],
            input=json.dumps(request), text=True, encoding='utf-8', capture_output=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='', flush=True)
        if action == 'stop' and result.returncode == 255 and 'REQUESTING_POD_STOP' in result.stdout:
            print('SSH disconnected after the stop request. Check that the RunPod console says Stopped.', flush=True)
            return None
        if result.returncode:
            raise RuntimeError(f'Remote {action} failed (exit {result.returncode}). The backup script will not issue another stop request.')
        if action == 'stop':
            print(result.stdout, end='', flush=True)
            if 'POD_STOP_ACCEPTED' not in result.stdout:
                raise RuntimeError('Stop acceptance was not confirmed; check the RunPod console')
            return None
        value = json.loads(result.stdout)
        if self.pod_id is not None and self.pod_id != value['pod_id']:
            raise RuntimeError('Connected pod identity changed')
        self.pod_id = value['pod_id']
        return value


def backup_and_stop(pod, args):
    print('Waiting for the full Mode A run. Keep this laptop awake and online.', flush=True)
    while not pod.call('status')['complete']:
        print(time.strftime('%H:%M:%S') + ' — still running; checking again in 60 seconds.', flush=True)
        time.sleep(60)
    print('Run complete. Verifying records and creating the pod archive...', flush=True)
    expected = pod.call('archive')
    folder = args.backups / ('mode_a_' + expected['manifest_sha256'][:12])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'stitch_mode_a.tar.gz'
    if not path.exists():
        temporary = folder / 'stitch_mode_a.tar.gz.partial'
        print('Downloading the complete results archive...', flush=True)
        subprocess.run(['scp', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                        '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
                        '-i', str(args.key), '-P', str(args.port),
                        args.destination + ':' + expected['archive'], str(temporary)], check=True)
        # Flush downloaded bytes before the pod can be stopped.
        with temporary.open('r+b') as stream:
            os.fsync(stream.fileno())
        validate_archive(temporary, expected)
        os.replace(temporary, path)
    else:
        validate_archive(path, expected)
    receipt = dict(expected, local_archive=str(path.resolve()), verified=True)
    receipt_path = folder / 'backup_verified.json'
    with receipt_path.open('w', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    print('Verified local backup: ' + str(path.resolve()), flush=True)
    print('Backup SHA256: ' + expected['sha256'], flush=True)
    pod.call('stop', backup_sha256=expected['sha256'])
    print('Backup is safe locally. Check the RunPod console for the final stopped status.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', default='root@157.157.221.29')
    parser.add_argument('--port', type=int, default=23274)
    parser.add_argument('--key', type=Path, default=Path.home() / '.ssh/id_ed25519')
    parser.add_argument('--project', default='/workspace/CrossModel_Study_registered')
    parser.add_argument('--backups', type=Path, default=ROOT / 'Backups')
    parser.add_argument('--check-only', action='store_true', help='Read-only SSH/pod-ID/CLI detection check; no download or stop')
    args = parser.parse_args()
    if not args.key.is_file():
        parser.error('SSH key does not exist: ' + str(args.key))
    try:
        pod = Pod(args)
        if args.check_only:
            value = pod.call('status')
            print('Read-only check passed. Pod: ' + value['pod_id'])
            print('Full Mode A run complete: ' + str(value['complete']))
            print('No stop request sent. This checks CLI availability, not stop API authorization.')
        else:
            backup_and_stop(pod, args)
    except (Exception, KeyboardInterrupt) as error:
        print('\nStopped backup automation: ' + str(error), file=sys.stderr)
        print('Check the pod manually. No stop is requested before local backup verification.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
