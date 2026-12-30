# The caller supplies arch and args. Call pq_nvidia_devices before pq_podman_nvidia_args.
if ! declare -F fail >/dev/null; then
    fail() { echo "$*" >&2; exit 2; }
fi

pq_nvidia_devices() {
    local LC_ALL=C dev reset_nullglob=
    nvidia_devs=()
    shopt -q nullglob || reset_nullglob=1
    shopt -s nullglob
    for dev in /dev/nvidia[0-9]*; do
        [[ -c $dev && ${dev##*/} =~ ^nvidia[0-9]+$ ]] || continue
        nvidia_devs+=("$dev")
    done
    if [[ $reset_nullglob ]]; then shopt -u nullglob; fi
}

pq_podman_nvidia_libs() {
    local LC_ALL=C multiarch dir lib base target reset_nullglob=
    local -A mounted=()
    case ${arch:-} in
        amd64) multiarch=x86_64-linux-gnu;;
        arm64) multiarch=aarch64-linux-gnu;;
        *) fail 'Unsupported CPU';;
    esac
    shopt -q nullglob || reset_nullglob=1
    shopt -s nullglob
    for dir in "/usr/lib/$multiarch" "/lib/$multiarch" "/usr/lib64"; do
        for lib in "$dir"/libcuda.so* "$dir"/libnvidia-ml.so* "$dir"/libnvidia-ptxjitcompiler.so* \
                   "$dir"/libnvidia-nvvm.so* "$dir"/libnvidia-gpucomp.so* "$dir"/libnvidia-cfg.so* \
                   "$dir"/libnvidia-allocator.so*; do
            [[ -f $lib ]] || continue
            base=${lib##*/}
            [[ ${mounted[$base]+set} ]] && continue
            target=$(realpath -e -- "$lib")
            args+=(-v "$target:/usr/lib/$multiarch/$base:ro")
            mounted[$base]=1
        done
    done
    if [[ $reset_nullglob ]]; then shopt -u nullglob; fi
    [[ ${mounted[libcuda.so.1]+set} && ${mounted[libnvidia-ml.so.1]+set} ]] ||
        fail 'Missing host NVIDIA userspace driver libraries'
    args+=(-e "TRITON_LIBCUDA_PATH=/usr/lib/$multiarch")
}

pq_podman_nvidia_args() {
    local dev smi
    # CDI hooks need a writable root and hide part of /proc from nested bwrap.
    [[ -c /dev/nvidiactl && -c /dev/nvidia-uvm ]] || fail 'Missing NVIDIA control or UVM device'
    args+=(--device /dev/nvidiactl --device /dev/nvidia-uvm)
    if [[ -c /dev/nvidia-uvm-tools ]]; then args+=(--device /dev/nvidia-uvm-tools); fi
    # The supervisor maps the GPU index to a device minor for the sandbox.
    for dev in "${nvidia_devs[@]}"; do args+=(--device "$dev"); done
    if [[ -f /usr/bin/nvidia-smi && -x /usr/bin/nvidia-smi ]]; then
        smi=$(realpath -e -- /usr/bin/nvidia-smi)
        args+=(-v "$smi:/usr/bin/nvidia-smi:ro")
    fi
    pq_podman_nvidia_libs
}
