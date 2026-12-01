#!/bin/bash
# HTCondor/cluster wrapper for run_bilby_bns.py on IGWN (LIGO Data Grid)
# machines: activates the shared cvmfs igwn conda env (bilby + lalsuite
# preinstalled) and runs the mlgw_bns-vs-bilby BNS case. Also fine to run
# directly inside tmux on an ldas-pcdev node.
set -e
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
cd "$(dirname "$0")"
# See run_bilby_bbh.sh for why this is prepended — TEOBResumS is a full EOB
# model (not a ROM) so it likely doesn't need this, but it's a harmless
# safety margin shared with the BBH case's lal_data/ directory.
export LAL_DATA_PATH="$(pwd)/../lal_data:$LAL_DATA_PATH"
exec python run_bilby_bns.py --npool "${1:-16}"
