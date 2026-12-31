#!/usr/bin/env bash
# Installs pinned toolchains, benchmark sources, and models inside the project folder. No sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
source toolchain/versions.env
source toolchain/env.sh
mkdir -p .toolchains .downloads .cache models

# fetch <url> <sha256|sha512> <checksum> <destination>
fetch() {
  local url=$1 algorithm=$2 checksum=$3 destination=$4
  if [[ ! -f $destination ]]; then
    curl -fsSL --retry 3 -o "$destination.part" "$url"
    mv "$destination.part" "$destination"
  fi
  echo "$checksum  $destination" | "${algorithm}sum" -c --quiet - || { echo "checksum mismatch: $destination"; exit 1; }
}

# unpack <archive> <name>: extracts into its own fresh directory
unpack() {
  local archive=$1 name=$2
  [[ -d .toolchains/$name ]] && return
  mkdir ".toolchains/$name"
  tar -xf "$archive" -C ".toolchains/$name" --strip-components=1
}

# checkout <repo> <commit> <destination>
checkout() {
  local repo=$1 commit=$2 destination=$3
  [[ -d $destination ]] && return
  git init -q "$destination"
  git -C "$destination" fetch -q --depth 1 "$repo" "$commit"
  git -C "$destination" checkout -q FETCH_HEAD
}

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
checkout https://github.com/karpathy/llama2.c "$LLAMA2C_COMMIT" .toolchains/llama2.c

MODELS=https://huggingface.co/karpathy/tinyllamas/resolve/$MODELS_COMMIT
fetch "$MODELS/stories15M.bin"              sha256 "$STORIES15M_SHA256"  models/stories15M.bin
fetch "$MODELS/stories260K/stories260K.bin" sha256 "$STORIES260K_SHA256" models/stories260K.bin

echo "installed:"
g++ --version | head -1
rustc --version
go version
java -version 2>&1 | head -1
mvn -version | head -1
echo "node $(node --version)"
uv run --no-project --python "$PYTHON_VERSION" python --version
