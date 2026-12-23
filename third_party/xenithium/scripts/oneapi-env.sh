#!/usr/bin/env bash
# The engine's toolchain environment: oneAPI 2026.2 with its own oneDNN (scripts/install-deps.sh installs both). Source
# it, do not run it:
#   source scripts/oneapi-env.sh
# XEN_ONEAPI=DIR picks another oneAPI (default /opt/intel/oneapi/2026.2); XEN_DNNL_ROOT=DIR another oneDNN install
# (unset = oneAPI's). Its lib dir goes FIRST in LD_LIBRARY_PATH: the binaries' RUNPATH yields to it, and oneapi-vars.sh
# puts oneAPI's libdnnl.so.3 (same soname) there. Changing it: delete build/CMakeCache.txt and rebuild.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md):
# a component-layout install with neither the umbrella dir nor setvars.sh falls back to compiler/2026.2*|latest; an
# XEN_ONEAPI folder with bin/icpx and lib/ but no oneapi-vars.sh (a conda or pip environment) is put on PATH /
# LD_LIBRARY_PATH as it is (such an environment often has libdnnl.so without its headers: XEN_DNNL_ROOT then).
case $- in *u*) _xen_nounset=1; set +u ;; *) _xen_nounset=0 ;; esac  # oneapi-vars.sh reads unset variables
_xen_oneapi=${XEN_ONEAPI:-/opt/intel/oneapi/2026.2}
_xen_dnnl=${XEN_DNNL_ROOT:-}
if [ -f "$_xen_oneapi/oneapi-vars.sh" ]; then
  . "$_xen_oneapi/oneapi-vars.sh" --force >/dev/null 2>&1
elif [ -n "${XEN_ONEAPI:-}" ] && [ -x "$XEN_ONEAPI/bin/icpx" ] && [ -d "$XEN_ONEAPI/lib" ]; then
  export PATH=$XEN_ONEAPI/bin${PATH:+:$PATH}
  export LD_LIBRARY_PATH=$XEN_ONEAPI/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
elif [ -f /opt/intel/oneapi/setvars.sh ]; then
  # component layout without the versioned umbrella dir (apt packages alone, e.g. the Docker image): each component's
  # newest version
  . /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
fi
if ! command -v icpx >/dev/null 2>&1; then
  # last resort: the component layout's compiler dir (newest 2026.2*, else latest) and its dnnl, put on PATH / LD_LIBRARY_PATH
  # (plain sh, as the rest of this file: no compgen or process substitution)
  _xen_root=${ONEAPI_ROOT:-/opt/intel/oneapi}
  _xen_cv=$({ command ls -1 "$_xen_root/compiler" 2>/dev/null | command grep '^2026\.2' || true; } | command sort -rV)
  _xen_dv=$({ command ls -1 "$_xen_root/dnnl" 2>/dev/null | command grep '^2026\.2' || true; } | command sort -rV)
  while IFS= read -r _xen_c; do
    [ -n "$_xen_c" ] && [ -x "$_xen_root/compiler/$_xen_c/bin/icpx" ] || continue
    _xen_c=$_xen_root/compiler/$_xen_c
    export PATH=$_xen_c/bin${PATH:+:$PATH}
    export LD_LIBRARY_PATH=$_xen_c/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    while IFS= read -r _xen_d; do
      [ -n "$_xen_d" ] && [ -f "$_xen_root/dnnl/$_xen_d/lib/libdnnl.so" ] || continue
      _xen_d=$_xen_root/dnnl/$_xen_d
      export DNNLROOT=$_xen_d LD_LIBRARY_PATH=$_xen_d/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} CPATH=$_xen_d/include${CPATH:+:$CPATH}
      break
    done <<EOF
$_xen_dv
latest
EOF
    break
  done <<EOF
$_xen_cv
latest
EOF
  unset _xen_root _xen_cv _xen_dv _xen_c _xen_d
fi
if [ -n "$_xen_dnnl" ] && [ -f "$_xen_dnnl/lib/libdnnl.so" ]; then
  export DNNLROOT=$_xen_dnnl
  export LD_LIBRARY_PATH=$_xen_dnnl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export CPATH=$_xen_dnnl/include${CPATH:+:$CPATH}
fi
[ "$_xen_nounset" = 1 ] && set -u
unset _xen_oneapi _xen_dnnl _xen_nounset
