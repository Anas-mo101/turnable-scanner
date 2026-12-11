# source this before running the host scripts:  source env.sh
# Points Python at the locally built libfreenect (installed under /mount/nvme/opt/libfreenect).
FN=${LIBFREENECT_PREFIX:-/mount/nvme/opt/libfreenect}
export LD_LIBRARY_PATH="$FN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$FN/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
