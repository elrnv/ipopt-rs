#!/usr/bin/env bash
set -euo pipefail

# macOS system shells strip DYLD_* variables on startup. Set the library path
# here, after the shell has started, so Cargo and its tests can find Fortran/TBB.
if [[ "${OSTYPE:-}" = darwin* && -n "${IPOPT_RUNTIME_LIBRARY_PATH:-}" ]]; then
  export DYLD_LIBRARY_PATH="$IPOPT_RUNTIME_LIBRARY_PATH${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

profile_flags=(--verbose)
case "${PROFILE:-debug}" in
  debug) ;;
  release) profile_flags+=(--release) ;;
  *) echo "Unknown PROFILE: $PROFILE" >&2; exit 1 ;;
esac

# There is no Cargo workspace: --all at the root does not run ipopt-sys tests.
cargo test --all "${profile_flags[@]}"
cargo test --manifest-path ipopt-sys/Cargo.toml "${profile_flags[@]}"
