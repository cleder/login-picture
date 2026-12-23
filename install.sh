#!/usr/bin/env bash
# requires uv: https://docs.astral.sh/uv/getting-started/installation/
set -e
# run from the checkout, wherever the script is called from
cd "$(dirname "$0")"
uv sync

script=~/recognize-login.sh
# macOS opens a .command file as a login item, but not a .sh file
if [[ "$(uname)" == Darwin ]]; then
    script=~/recognize-login.command
fi

echo '#!/usr/bin/env bash' >"$script"
echo "\"$PWD/.venv/bin/login-picture\" recognize" >>"$script"
chmod +x "$script"
