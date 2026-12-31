# Download helpers shared by every installer. Source this from the project root.

# fetch <url> <sha256|sha512> <checksum> <destination>
fetch() {
  local url=$1 algorithm=$2 checksum=$3 destination=$4
  if [[ ! -f $destination ]]; then
    curl -fsSL --retry 3 -C - -o "$destination.part" "$url"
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

# unpack_wheel <wheel> <name>: a Python wheel is a zip file, here used only for the native libraries inside
unpack_wheel() {
  local wheel=$1 name=$2
  [[ -d .toolchains/$name ]] && return
  mkdir ".toolchains/$name"
  python3 -I -m zipfile -e "$wheel" ".toolchains/$name"
}

# checkout <repo> <commit> <destination>
checkout() {
  local repo=$1 commit=$2 destination=$3
  [[ -d $destination ]] && return
  git init -q "$destination"
  git -C "$destination" fetch -q --depth 1 "$repo" "$commit"
  git -C "$destination" checkout -q FETCH_HEAD
}
