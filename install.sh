#!/usr/bin/env bash
# requires uv: https://docs.astral.sh/uv/getting-started/installation/
set -e
uv sync

echo '#!/usr/bin/env bash' >~/recognize-login.sh
echo "\"$PWD/.venv/bin/login-picture\" recognize" >>~/recognize-login.sh
chmod +x ~/recognize-login.sh
