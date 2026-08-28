[CmdletBinding()]
param(
    [string]$SshHost = 'mh8',
    [string]$RemoteBase = '/home/hke/work/project/mlsbm/mmp-coal-pipeline',
    [string]$Command = '/opt/conda/bin/python -m jupyter nbconvert --to notebook --execute demo.ipynb --output executed.ipynb --output-dir "$MMP_RESULT_DIR" --ExecutePreprocessor.timeout=-1',
    [string]$LocalResults = '.mh8-results',
    [switch]$SkipGitHubPush
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-Native {
    param(
        [Parameter(Mandatory)] [string]$FilePath,
        [Parameter(Mandatory)] [string[]]$ArgumentList
    )

    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($ArgumentList -join ' ')"
    }
}

function ConvertTo-Base64Utf8 {
    param([Parameter(Mandatory)] [string]$Text)
    [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Text))
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repoRoot
try {
    Write-Host '[1/7] Checking local Git repository...'
    Invoke-Native git @('rev-parse', '--is-inside-work-tree')

    $gitStatus = (& git status --porcelain=v1)
    if ($LASTEXITCODE -ne 0) {
        throw 'Unable to inspect local Git status.'
    }
    if ($gitStatus) {
        Write-Host $gitStatus
        throw 'The local repository has uncommitted changes. Commit or stash them before deployment.'
    }

    $commit = (& git rev-parse HEAD).Trim()
    $branch = (& git branch --show-current).Trim()
    if (-not $commit) {
        throw 'Unable to resolve HEAD.'
    }

    if (-not $SkipGitHubPush) {
        Write-Host '[2/7] Verifying that HEAD is present on origin...'
        Invoke-Native git @('fetch', '--quiet', 'origin')
        & git merge-base --is-ancestor $commit 'origin/main'
        if ($LASTEXITCODE -ne 0) {
            throw "HEAD $commit is not present on origin/main. Push or merge it first, or use -SkipGitHubPush intentionally."
        }
    }
    else {
        Write-Host '[2/7] Skipping GitHub verification by request.'
    }

    $runId = '{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $commit.Substring(0, 8)
    $remoteBare = "$RemoteBase/repository.git"
    $remoteRun = "$RemoteBase/runs/$runId"
    $remoteRef = "refs/pipeline/$runId"

    Write-Host '[3/7] Preparing the remote Git store...'
    $prepareScript = @"
set -euo pipefail
mkdir -p '$RemoteBase/runs'
if [ ! -d '$remoteBare' ]; then
  git init --bare '$remoteBare'
fi
"@
    $prepareEncoded = ConvertTo-Base64Utf8 $prepareScript
    Invoke-Native ssh @($SshHost, "echo '$prepareEncoded' | base64 -d | bash")

    Write-Host '[4/7] Uploading the exact local commit...'
    Invoke-Native git @('push', '--force', "$SshHost`:$remoteBare", "$commit`:$remoteRef")

    $commandEncoded = ConvertTo-Base64Utf8 $Command
    $remoteScript = @"
set -euo pipefail
umask 077

REMOTE_BARE='$remoteBare'
REMOTE_RUN='$remoteRun'
COMMIT='$commit'
BRANCH='$branch'
COMMAND_B64='$commandEncoded'

if [ -e "`$REMOTE_RUN" ]; then
  echo "Refusing to reuse existing run directory: `$REMOTE_RUN" >&2
  exit 20
fi

mkdir -p "`$REMOTE_RUN/work" "`$REMOTE_RUN/results"
git --git-dir="`$REMOTE_BARE" --work-tree="`$REMOTE_RUN/work" checkout --force "`$COMMIT" -- .

export MMP_RUN_ID='$runId'
export MMP_RESULT_DIR="`$REMOTE_RUN/results"
export MMP_WORK_DIR="`$REMOTE_RUN/work"
printf '%s\n' "`$COMMIT" > "`$REMOTE_RUN/results/commit.txt"
printf '%s\n' "`$BRANCH" > "`$REMOTE_RUN/results/branch.txt"
printf '%s\n' "`$(printf '%s' "`$COMMAND_B64" | base64 -d)" > "`$REMOTE_RUN/results/command.txt"
date --iso-8601=seconds > "`$REMOTE_RUN/results/started-at.txt"

cd "`$REMOTE_RUN/work"
set +e
bash -lc "`$(printf '%s' "`$COMMAND_B64" | base64 -d)" 2>&1 | tee "`$REMOTE_RUN/results/run.log"
status=`${PIPESTATUS[0]}
set -e

printf '%s\n' "`$status" > "`$REMOTE_RUN/results/exit-code.txt"
date --iso-8601=seconds > "`$REMOTE_RUN/results/finished-at.txt"
if [ -d scratch ]; then
  cp -a scratch "`$REMOTE_RUN/results/scratch"
fi

exit "`$status"
"@

    Write-Host "[5/7] Running $runId on $SshHost..."
    $remoteEncoded = ConvertTo-Base64Utf8 $remoteScript
    & ssh $SshHost "echo '$remoteEncoded' | base64 -d | bash"
    $remoteExitCode = $LASTEXITCODE

    Write-Host '[6/7] Downloading logs and results...'
    $localResultRoot = Join-Path $repoRoot $LocalResults
    $localRun = Join-Path $localResultRoot $runId
    New-Item -ItemType Directory -Path $localRun -Force | Out-Null
    Invoke-Native scp @('-r', "$SshHost`:$remoteRun/results/.", $localRun)

    $manifest = [ordered]@{
        runId          = $runId
        sshHost        = $SshHost
        remoteRun      = $remoteRun
        localResults   = $localRun
        branch         = $branch
        commit         = $commit
        command        = $Command
        remoteExitCode = $remoteExitCode
        downloadedAt   = (Get-Date).ToString('o')
    }
    $manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $localRun 'manifest.json') -Encoding utf8

    Write-Host '[7/7] Pipeline complete.'
    Write-Host "Local results: $localRun"
    if ($remoteExitCode -ne 0) {
        throw "The remote command failed with exit code $remoteExitCode. Results and run.log were still downloaded."
    }
}
finally {
    Pop-Location
}
