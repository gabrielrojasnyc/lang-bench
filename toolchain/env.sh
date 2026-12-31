# Source this to use the project's own toolchains. Nothing outside the project folder is touched.
LANG_BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$LANG_BENCH/.toolchains"
C="$LANG_BENCH/.cache"
export LANG_BENCH
export JAVA_HOME="$T/jdk"
export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"
export GOPATH="$C/go" GOCACHE="$C/go-build" GOTOOLCHAIN=local
export UV_PYTHON_INSTALL_DIR="$T/python" UV_CACHE_DIR="$C/uv" UV_PYTHON_PREFERENCE=only-managed
export npm_config_cache="$C/npm" npm_config_update_notifier=false
export MAVEN_ARGS="-Dmaven.repo.local=$C/m2"
export PATH="$T/go/bin:$T/jdk/bin:$T/node/bin:$T/maven/bin:$T/uv:$T/cargo/bin:$PATH"
unset T C
