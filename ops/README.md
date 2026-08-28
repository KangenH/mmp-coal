# mh8 experiment pipeline

`invoke-mh8-pipeline.ps1` deploys the current committed revision, runs an experiment on `mh8`, streams its log, and downloads the results. It does not require Codex or a VS Code remote window.

## Safety model

- The local repository must be clean.
- By default, the deployed commit must already be contained in `origin/main`.
- The existing remote working copy at `/home/hke/work/project/mlsbm/mmp-coal-main` is never modified.
- Every experiment gets a new timestamped remote and local directory.
- Results are downloaded even when the remote command fails.

## Default run

From PowerShell in the repository root:

```powershell
.\ops\invoke-mh8-pipeline.ps1
```

The default command executes `demo.ipynb` with the repository's small `nbclient` runner. This avoids importing `nbconvert` and its optional HTML dependencies. The absolute `/opt/conda/bin/python` path is intentional because non-interactive SSH sessions do not load the interactive Conda environment. Downloaded files are written under `.mh8-results/<run-id>/` and include:

- `executed.ipynb`
- `run.log`
- `exit-code.txt`
- commit, branch, command, and timestamps
- a copy of `scratch/`, when the experiment creates it
- `manifest.json`, generated locally

## Custom command

```powershell
.\ops\invoke-mh8-pipeline.ps1 -Command 'python -m mmpcoal.mmp_train'
```

The remote command runs with these environment variables:

- `MMP_RUN_ID`
- `MMP_RESULT_DIR`
- `MMP_WORK_DIR`

Custom programs should write outputs to `$MMP_RESULT_DIR` when practical.

Use `-SkipGitHubPush` only when intentionally testing a local commit that has not been merged into `origin/main`:

```powershell
.\ops\invoke-mh8-pipeline.ps1 -SkipGitHubPush
```

SSH may request a password for preparation, upload, execution, and download when the server enforces password authentication.

Git uploads explicitly use Windows OpenSSH so they share the key already unlocked in the Windows `ssh-agent`.
