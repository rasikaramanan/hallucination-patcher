# Publish this study on the MATCHA branch

Target: https://github.com/rasikaramanan/hallucination-patcher.git

The remote was checked before preparing these instructions: it has `main`,
`dola-study`, `mistral-study`, `qa-paraphrase-study`, and `sae-features`; `MATCHA`
does not yet exist. This local checkout has its own scientific registration
history. Publishing that history directly to the new branch preserves the
original registration and implementation commit IDs used by the verifiers.

## Ignore rules

The root `.gitignore` is bound by the pre-registration checker. Preserve its
bytes. It already excludes Python caches, environments, model caches, `.pt`,
`.npy`, `.npz`, `.tar.gz`, logs, `States/`, and preliminary registration reviews.

`publication.gitignore` supplies additional rules for backup directories,
runtime dot-lock files, temporary archives, model weight formats, local secrets,
and stitching pilots. Apply these to Git's local exclude file from PowerShell:

```powershell
Set-Location "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study"
Get-Content -LiteralPath publication.gitignore | Add-Content -LiteralPath .git/info/exclude
```

These supplementary rules are local to this checkout. The rules file is tracked
so collaborators can apply it after cloning; `.git/info/exclude` itself is not
published. Ignore rules do not remove files already tracked in Git.

Keep code, tests, documentation, licenses, frozen inputs, the full JSON trial
records, small map metrics/manifests, and numerical reports/plots in Git. Large
arrays, checkpoints and archives remain in the existing separate backups. No
current or historical tracked file exceeds 50 MiB in the pre-publication audit.

## Prepare any new results

The original scientific inputs and finished outputs must remain unchanged.
Stage specific result directories rather than forcing ignored arrays into Git:

```powershell
git add -- README.md PUBLISHING.md publication.gitignore Maps/lima Runs/stitching/mode_a
git diff --cached --stat
git status --short
```

The initial publication files have been staged locally. The background commit
attempt reached this computer's configured GPG signer, whose interactive signing
prompt timed out. Complete the commit from your own PowerShell window and unlock
the signing key when prompted. The signing configuration has been preserved.
The registered checker can be run before publishing:

```powershell
python -I Scripts/check_preregistration.py
```

## Create the GitHub branch

From this study checkout, with the current committed study selected:

```powershell
git remote add origin https://github.com/rasikaramanan/hallucination-patcher.git
git switch -c MATCHA
git commit -m "Publish MATCHA cross-model activation patching study"
git push -u origin MATCHA
```

The first command is for the current checkout, which had no remote configured
when checked. If it reports that `origin` already exists, inspect `git remote -v`
instead of replacing it blindly. If local `MATCHA` already exists, inspect its
history before switching. A regular push creates only the requested branch and
preserves existing remote branches; no history rewrite or unrelated-history merge
is needed. GitHub authentication must use an account with write permission.

After a successful push, view:
https://github.com/rasikaramanan/hallucination-patcher/tree/MATCHA
