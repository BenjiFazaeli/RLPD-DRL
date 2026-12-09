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
# For the optional pen-binary-v0 task this script also installs the
# mj_envs fork from the reference README as an editable package from a
# recursive clone on scratch. Its setup.py packages no XML assets, no
# Adroit meshes (a git submodule), and not even mj_envs/utils (which has
# no __init__.py), so a wheel built from the git source cannot load the
# environments; the editable install is the only route that works. The
# step runs only once the project venv exists, so on a fresh machine
# re-source this script after `uv sync --extra d4rl`.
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

# The mj_envs fork pins the commit the lockfile era was tested against,
# so re-sourcing never silently tracks upstream.
_RLPD_MJ_ENVS_SRC="$RLPD_SCRATCH/src/mj_envs"
_RLPD_MJ_ENVS_COMMIT="ce2d73bb6b3f1114465553eeaaa2f86fc1daf1ea"
_RLPD_VENV_PY="${UV_PROJECT_ENVIRONMENT:-}/bin/python"

if [ ! -f "$_RLPD_MJ_ENVS_SRC/setup.py" ]; then
    echo "setup_env.sh: cloning the mj_envs fork (with submodules)" >&2
    mkdir -p "$RLPD_SCRATCH/src"
    git clone --quiet "https://github.com/philipjball/mj_envs.git" \
        "$_RLPD_MJ_ENVS_SRC"
    git -C "$_RLPD_MJ_ENVS_SRC" checkout --quiet "$_RLPD_MJ_ENVS_COMMIT"
    git -C "$_RLPD_MJ_ENVS_SRC" submodule --quiet update --init --recursive
fi

# uv sync removes packages the lockfile does not know, so reinstall the
# editable package whenever it has gone missing. --no-deps keeps pip from
# downgrading mujoco-py to the fork's stale <2.1 pin.
if [ -x "$_RLPD_VENV_PY" ] && [ -f "$_RLPD_MJ_ENVS_SRC/setup.py" ] \
    && ! "$_RLPD_VENV_PY" -c "import importlib.util, sys; \
sys.exit(0 if importlib.util.find_spec('mj_envs') else 1)" \
        >/dev/null 2>&1; then
    echo "setup_env.sh: installing mj_envs into the project venv" >&2
    uv pip install --python "$_RLPD_VENV_PY" --no-deps --quiet \
        -e "$_RLPD_MJ_ENVS_SRC"
fi

unset _RLPD_MESA_PREFIX _RLPD_MAMBA
unset _RLPD_MJ_ENVS_SRC _RLPD_MJ_ENVS_COMMIT _RLPD_VENV_PY

# mujoco-py on a node with an NVIDIA device refuses to import unless the
# nvidia driver library directory is on LD_LIBRARY_PATH, and would then
# compile a separate GPU rendering variant. Physics always steps on the
# processor and this project never renders, so force the already proven
# processor build everywhere.
export MUJOCO_PY_FORCE_CPU=1
