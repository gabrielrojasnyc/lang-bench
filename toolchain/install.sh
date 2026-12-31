#!/usr/bin/env bash
# Installs the six pinned language toolchains inside the project folder. No sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
source toolchain/versions.env
source toolchain/env.sh
source toolchain/fetch.sh
mkdir -p .toolchains .downloads .cache models

fetch "$GO_URL"     sha256 "$GO_SHA256"     .downloads/go.tar.gz
fetch "$JDK_URL"    sha256 "$JDK_SHA256"    .downloads/jdk.tar.gz
fetch "$NODE_URL"   sha256 "$NODE_SHA256"   .downloads/node.tar.xz
fetch "$MAVEN_URL"  sha512 "$MAVEN_SHA512"  .downloads/maven.tar.gz
fetch "$UV_URL"     sha256 "$UV_SHA256"     .downloads/uv.tar.gz
fetch "$RUSTUP_URL" sha256 "$RUSTUP_SHA256" .downloads/rustup-init

unpack .downloads/go.tar.gz go
unpack .downloads/jdk.tar.gz jdk
unpack .downloads/node.tar.xz node
unpack .downloads/maven.tar.gz maven
unpack .downloads/uv.tar.gz uv

chmod +x .downloads/rustup-init
[[ -d .toolchains/cargo ]] || .downloads/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain "$RUST_VERSION"
uv python install --no-bin "$PYTHON_VERSION"

checkout https://github.com/google/benchmark "$GBENCH_COMMIT"   .toolchains/google-benchmark

echo "installed:"
g++ --version | head -1
rustc --version
go version
java -version 2>&1 | head -1
mvn -version | head -1
echo "node $(node --version)"
uv run --no-project --python "$PYTHON_VERSION" python --version
