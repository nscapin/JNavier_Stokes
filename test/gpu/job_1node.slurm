#!/bin/bash
#SBATCH --job-name=jns_gpu_1node
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:4
#SBATCH --partition=cimes
#SBATCH --qos=cimes-gpu
#SBATCH --time=02:00:00
#SBATCH --account=cimes3            # tiger3: GPUs only through -p cimes --qos=cimes-gpu
# CPU references (4 tasks), then 1, 2 and 4 GPUs on this node, for each case.
module purge; module load julia/1.13.1 openmpi/cuda-12.6/gcc/4.1.6
export JULIA_PROJECT=$SLURM_SUBMIT_DIR/env             # submit from test/gpu
mkdir -p $SLURM_SUBMIT_DIR/../runs/gpu && cd $SLURM_SUBMIT_DIR/../runs/gpu
for c in ${CASES:-tgv3d duct channel}; do
  [ -e ref_$c/fld_u.bin ] || srun -n 4 julia $SLURM_SUBMIT_DIR/gpu_case.jl $c cpu ref_$c > ref_$c.log 2>&1
  for g in 1 2 4; do
    srun -n $g julia $SLURM_SUBMIT_DIR/gpu_case.jl $c gpu gpu${g}_$c > gpu${g}_$c.log 2>&1
    julia $SLURM_SUBMIT_DIR/compare.jl ref_$c gpu${g}_$c >> compare.txt 2>&1
  done
done
