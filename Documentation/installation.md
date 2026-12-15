# Installation

Use CPython 3.12 on a 64-bit machine. Run all commands from the repository
root, where `Experiments/`, `Configurations/` and `Analysis/` are siblings.

## Create an isolated environment

### Linux or macOS with a POSIX shell

```sh
python3.12 -m venv .venv
. .venv/bin/activate
```

### Windows with PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install and verify

If activation is unavailable, call the virtual environment's Python
executable directly in place of `python`. Install the pinned packages and
verify the installation.

```sh
python -m pip install -r Experiments/requirements.lock.txt
python -m pip check
python -B Analysis/verify_release.py
python -B -m Experiments doctor
python -B Configurations/prepare.py --all --check-only
```

The verifier needs only the standard library and checks file content.
The doctor checks runtime capabilities. Preparing the studies in memory
verifies the original tasks, random streams and estimator plans against the
local runtime. These steps do not start simulation jobs.

## Troubleshooting

- **Import errors.** Confirm the current directory and run
  `python -c "import sys; print(sys.executable)"` to identify the interpreter.
- **Source signature mismatch.** Restore the release files and their original
  line endings. The [.gitattributes](../.gitattributes) rules preserve the
  bytes of the hashed inputs on checkout. Keep new helper scripts outside
  the frozen package.
- **Different system or Python version.** Generate local manifests under a
  fresh output root. A checkpoint belongs to the environment that created it.
- **Fonts.** The reference PDFs use Times New Roman with STIX math. Matplotlib
  uses STIXGeneral or DejaVu Serif if the preferred text face is unavailable.
  No font files are distributed here. When fonts or rendering libraries
  differ, verify the numerical inputs and labels before comparing pixels.
- **Long paths on Windows.** A short checkout path leaves space for nested
  per-task files. The release archives can be read directly without extracting
  thousands of files.
- **Headless execution.** Rendering uses the Agg backend and a writable
  Matplotlib cache. No display, GPU, scheduler or quantum hardware is required
  to reproduce the figures.
