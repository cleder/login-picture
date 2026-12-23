#!/usr/bin/env bash
# requires uv: https://docs.astral.sh/uv/getting-started/installation/
set -e
# run from the checkout, wherever the script is called from
cd "$(dirname "$0")"
uv sync

echo '#!/usr/bin/env bash' >~/recognize-login.sh
echo "\"$PWD/.venv/bin/login-picture\" recognize" >>~/recognize-login.sh
chmod +x ~/recognize-login.sh
