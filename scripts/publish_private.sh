#!/usr/bin/env bash
# Run only in a fresh release extracted from the ZIP. Publish exactly manifest-listed text files.
set -euo pipefail
cd "$(dirname "$0")/.."
export GH_HOST=github.com
name=FaceRoPE-FlashVSR
expected="${1:-}"
if [[ -z "$expected" ]]; then
    read -r -p "Target GitHub username (not email): " expected
fi
[[ "$expected" =~ ^[[:alnum:]][[:alnum:]-]*$ ]] || { echo 'Invalid login' >&2; exit 1; }
for bin in git gh python3; do
    command -v "$bin" >/dev/null || { echo "Missing $bin" >&2; exit 1; }
done
if [[ -e .git ]] || git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo 'Extract a fresh release outside any Git worktree.' >&2; exit 1
fi
if [[ ! -f RELEASE.sha256 ]]; then
    echo 'Use the supplied distribution ZIP with its release manifest.' >&2; exit 1
fi
python3 - <<'PY'
import hashlib
from pathlib import Path
root = Path.cwd()
for row in Path('RELEASE.sha256').read_text().splitlines():
    checksum, filename = row.split('  ', 1)
    path = Path(filename)
    if path.is_absolute() or path.resolve() != root / path or '..' in path.parts or '.git' in path.parts:
        raise SystemExit('Unsafe manifest path')
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise SystemExit('Modified release file: '+filename)
PY
if ! gh auth status --hostname github.com >/dev/null 2>&1; then
    gh auth login --hostname github.com --web --git-protocol https --scopes workflow
fi
owner=$(gh api user --jq .login)
if [[ "$owner" != "$expected" ]]; then
    echo 'GitHub account differs from the requested username. Switch accounts in gh and retry.' >&2; exit 1
fi
slug="$owner/$name"
if ! gh repo view "$slug" --json visibility >/dev/null 2>&1; then
    gh repo create "$slug" --private --description "Reference-guided full-frame video super-resolution"
fi
private_check() {
    [[ "$(gh repo view "$slug" --json visibility,nameWithOwner --jq '.nameWithOwner + " " + .visibility')" == "$slug PRIVATE" ]] ||
        { echo 'Could not confirm the exact private repository. No push.' >&2; exit 1; }
}
private_check
url="https://github.com/$slug.git"
auth_git() {
    git -c credential.helper= -c 'credential.https://github.com.helper=!gh auth git-credential' "$@"
}
refs=$(auth_git ls-remote "$url")
[[ -z "$refs" ]] || { echo 'Remote already contains refs. No push.' >&2; exit 1; }
git init -q
git symbolic-ref HEAD refs/heads/main
while IFS= read -r row; do
    git add -- "${row#*  }"
done < RELEASE.sha256
git -c user.name='FaceRoPE Research' -c user.email='facerope@users.noreply.github.com' \
    commit -qm 'Add FaceRoPE full-frame adapter, four-GPU pipeline and tests'
git remote add origin "$url"
private_check
auth_git push -u origin main
private_check
[[ "$(auth_git ls-remote origin refs/heads/main | cut -f1)" == "$(git rev-parse HEAD)" ]]
echo "Verified private repository and main commit at https://github.com/$slug"
