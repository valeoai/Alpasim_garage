# Source me: the environment for using this repository from an external harness (alpasim_garage, README section 16).
#
#   source <this repo>/env.sh
#   python -c "from alpasim_garage.env import AlpasimDriveEnv"
#
# It loads config.sh (your site's settings) and lib/common.sh's modules, activates the alpasim env, and exports
# what a harness reads:
#   ALPASIM_REPO, ALPASIM_ROOT   the AlpaSim checkout (two names for it)
#   ALPASIM_PAI_ROOT             the PAI scenes' root (nre-artifacts/all-usdzs, read-only is enough)
#   ALPASIM_PAI_CACHE            a writable folder of the harness's own, if it wants one ($PROJECT/.cache/alpasim_pai)
#   NRE_SIF, NRE_IMAGE, NRE_HARMONIZER_DIR   the renderer's image and harmonizer (config.sh)
#   PYTHONPATH                   this repository first
#
# An AlpaSim install made another way (for example a uv venv): set ALPASIM_SITE_ENV to a script that activates it
# and sets its paths (ALPASIM_ROOT or ALPASIM_REPO, ALPASIM_PAI_ROOT, NRE_SIF, ...). It is sourced first, and this
# repository's env is then neither activated nor its modules loaded; config.sh only fills in what the script left
# unset. PROJECT must still be set (config.sh), as the base of the defaults.

_garage_root=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)

if [ -n "${ALPASIM_SITE_ENV:-}" ]; then
  # shellcheck disable=SC1090
  source "$ALPASIM_SITE_ENV" || return 1
fi
# The AlpaSim checkout under either name: this repository calls it ALPASIM_REPO, other tools ALPASIM_ROOT.
if [ -z "${ALPASIM_REPO:-}" ] && [ -n "${ALPASIM_ROOT:-}" ]; then export ALPASIM_REPO=$ALPASIM_ROOT; fi

HPC_ROOT=$_garage_root
# lib/common.sh exits on config.sh errors, which would close the caller's interactive shell when sourced.
if ! (source "$_garage_root/config.sh") >/dev/null 2>&1; then
  (source "$_garage_root/config.sh") || true
  unset _garage_root
  return 1
fi
# shellcheck source=lib/common.sh
source "$_garage_root/lib/common.sh" || return 1
if [ -z "${ALPASIM_SITE_ENV:-}" ]; then
  load_modules
  activate_env
fi

export ALPASIM_ROOT=${ALPASIM_ROOT:-$ALPASIM_REPO}
export ALPASIM_PAI_CACHE=${ALPASIM_PAI_CACHE:-$PROJECT/.cache/alpasim_pai}
export GIT_PYTHON_REFRESH=quiet
export ALPASIM_GARAGE_ROOT=$_garage_root
export ALPASIM_GARAGE_SHA=${ALPASIM_GARAGE_SHA:-$(git -C "$_garage_root" rev-parse --short HEAD 2>/dev/null || echo local)}
case ":${PYTHONPATH:-}:" in
  *":$_garage_root:"*) ;;
  *) export PYTHONPATH=$_garage_root${PYTHONPATH:+:$PYTHONPATH} ;;
esac
unset _garage_root
