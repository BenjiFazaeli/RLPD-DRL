# Prepares the legacy MuJoCo stack for the d4rl extra and exports the
# build environment mujoco-py needs to compile on first import. Source it
# after scripts/env.sh (it sources env.sh itself if needed); it is
# idempotent and safe to re-source. The route encoded here was verified
# on the cluster: the MuJoCo 2.1.0 binaries go to scratch, and OSMesa
# and GLEW come from a micromamba prefix holding conda-forge
# mesalib 21.2.5 and glew, because the system lacks OSMesa, no
# environment module provides Mesa, and Mesa releases after classic
# OSMesa was removed do not ship libOSMesa.
#
# Usage: source scripts/setup_env.sh

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "setup_env.sh: source this script instead of executing it" >&2
    exit 1
fi

if [ -z "${RLPD_SCRATCH:-}" ]; then
    # shellcheck source=env.sh
    source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
fi

_RLPD_MESA_PREFIX="$RLPD_SCRATCH/mesa-prefix"
_RLPD_MAMBA="$RLPD_SCRATCH/tools/bin/micromamba"

if [ ! -f "$MUJOCO_PY_MUJOCO_PATH/bin/libmujoco210.so" ]; then
    echo "setup_env.sh: downloading the MuJoCo 2.1.0 binaries" >&2
    mkdir -p "$RLPD_SCRATCH/mujoco"
    curl -sL --max-time 300 \
        -o "$RLPD_SCRATCH/mujoco/mujoco210.tar.gz" \
        "https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz"
    tar -xzf "$RLPD_SCRATCH/mujoco/mujoco210.tar.gz" \
        -C "$RLPD_SCRATCH/mujoco"
    rm -f "$RLPD_SCRATCH/mujoco/mujoco210.tar.gz"
fi

if [ ! -f "$_RLPD_MESA_PREFIX/lib/libOSMesa.so" ]; then
    echo "setup_env.sh: building the Mesa and GLEW prefix" >&2
    if [ ! -x "$_RLPD_MAMBA" ]; then
        mkdir -p "$RLPD_SCRATCH/tools"
        curl -sL --max-time 120 \
            "https://micro.mamba.pm/api/micromamba/linux-64/latest" \
            | tar -xj -C "$RLPD_SCRATCH/tools" bin/micromamba
    fi
    "$_RLPD_MAMBA" create -y -q -p "$_RLPD_MESA_PREFIX" \
        -c conda-forge "mesalib=21.2.5" glew
fi

# Prepend each path only once so re-sourcing stays clean.
case ":${CPATH:-}:" in
    *":$_RLPD_MESA_PREFIX/include:"*) ;;
    *)
        export CPATH="$_RLPD_MESA_PREFIX/include${CPATH:+:$CPATH}"
        ;;
esac
case ":${LIBRARY_PATH:-}:" in
    *":$_RLPD_MESA_PREFIX/lib:"*) ;;
    *)
        export LIBRARY_PATH="$_RLPD_MESA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
        ;;
esac
case ":${LD_LIBRARY_PATH:-}:" in
    *":$_RLPD_MESA_PREFIX/lib:"*) ;;
    *)
        export LD_LIBRARY_PATH="$_RLPD_MESA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
esac

unset _RLPD_MESA_PREFIX _RLPD_MAMBA

# mujoco-py on a node with an NVIDIA device refuses to import unless the
# nvidia driver library directory is on LD_LIBRARY_PATH, and would then
# compile a separate GPU rendering variant. Physics always steps on the
# processor and this project never renders, so force the already proven
# processor build everywhere.
export MUJOCO_PY_FORCE_CPU=1
