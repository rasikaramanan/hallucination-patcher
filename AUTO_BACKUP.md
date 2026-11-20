# Automatic Mode A backup and pod stop

Run this on the Windows laptop while Mode A continues in tmux on the pod:

```powershell
python -I "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study\Scripts\backup_mode_a_when_done.py"
```

Defaults: `root@157.157.221.29`, port `23274`, key `~/.ssh/id_ed25519`, remote
project `/workspace/CrossModel_Study_registered`. Connection details can be changed
with `--destination`, `--port`, `--key`, and `--project`.

Keep PowerShell open and the laptop awake and online. The watcher does not prevent
sleep. SSH must work without an interactive password/key passphrase prompt; an
encrypted key can be loaded into the SSH agent beforehand. The first connection
must already have its host key verified through a normal SSH login.

Noninteractive SSH can omit RunPod's injected environment. The helper recovers
only `RUNPOD_POD_ID` and `RUNPOD_API_KEY` from `/proc/1/environ` or the template's
`/etc/rp_environment`, without executing that file or printing its credentials.
Conflicting pod IDs cause a hard stop. `--check-only` performs a read-only
connection/identity/CLI availability check without downloading or stopping;
CLI help availability does not establish stop API authorization.

The script checks completion every 60 seconds, verifies the full production run
with the existing CPU verifier, and archives the complete run directory (including
mapped vectors) and `licenses/`. It downloads the archive into
`Backups/mode_a_<manifest-prefix>/stitch_mode_a.tar.gz`, verifies its SHA256 against
the pod, reads all archive files without extracting over existing results, checks
the main-run manifest/counts, and writes `backup_verified.json`.

Only then does it request **Stop** through the pod's installed `runpodctl`, using
its existing pod-scoped credentials. No API key is copied to the laptop. Both
modern `runpodctl pod stop` and legacy `runpodctl stop pod` syntax are supported.
The connected pod ID must remain unchanged throughout. No terminate/delete command
is used. Check the RunPod console for the final stopped state; an SSH disconnect
during the stop request alone does not prove that stopping succeeded.

A connection, verification, download, or integrity failure ends the watcher
without issuing a stop request. The pod may remain billable in that case; fix the
problem and rerun the watcher. A previously downloaded archive is reverified
instead of overwritten. This script does not inspect repair outcomes or alter the
experiment, its selection, or its running output. It does not back up model caches;
the earlier LIMA, map, and TriviaQA backups remain necessary.

Storage retained by RunPod may still incur charges after stopping the GPU.
CLI reference: <https://docs.runpod.io/runpodctl/reference/runpodctl-pod>

Local synthetic checks (no pod connections or stop requests):

```powershell
python -I "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study\Tests\test_backup_mode_a.py"
```
