# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/lvw-musictag/security/advisories/new>

Say what you found and how to reproduce it. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

The most useful reports are about the download scripts in `scripts/` and `run.sh`, which pass downloaded audio to ffmpeg, the model download check in `js/musictag.ts` (`fetchVerified`), and the GitHub Actions workflow in this repository.

## Supported versions

Only the latest version on the `main` branch and the newest model on Hugging Face are supported.
