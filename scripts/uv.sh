#!/usr/bin/env sh
# Run uv wherever it is installed: on PATH, as a module of a Python on PATH (pip install uv),
# as a module of the Python a virtual environment was created from, or where its installer
# puts it. The hooks and scripts/check.sh call this instead of uv itself, because they run
# with the PATH of whatever started git: an editor's terminal that activated .venv (whose own
# python has no uv), or a graphical client that never read the shell profile.
# Usage: scripts/uv.sh <uv arguments...>

if command -v uv >/dev/null 2>&1; then
  exec uv "$@"
fi

holds_uv() {
  "$1" -m uv --version >/dev/null 2>&1
}

carriage_return=$(printf '\r')
for python in python python3; do
  command -v "$python" >/dev/null 2>&1 || continue
  if holds_uv "$python"; then
    exec "$python" -m uv "$@"
  fi
  # The python of a virtual environment: look in the installation it was created from,
  # <base>\python.exe on Windows and <base>/bin/python3 elsewhere.
  base=$("$python" -c 'import sys; print(sys.base_prefix)' 2>/dev/null) || continue
  base=${base%"$carriage_return"}
  for interpreter in "$base/python" "$base/bin/python3"; do
    if holds_uv "$interpreter"; then
      exec "$interpreter" -m uv "$@"
    fi
  done
done

for installed in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
  if [ -x "$installed" ]; then
    exec "$installed" "$@"
  fi
done

echo "x uv is required (https://docs.astral.sh/uv/)." >&2
exit 1
