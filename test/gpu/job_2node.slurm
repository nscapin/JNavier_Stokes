#!/bin/bash
#SBATCH --job-name=jns_gpu_nnode
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=cimes
#SBATCH --qos=cimes-gpu
#SBATCH --time=01:30:00
#SBATCH --account=cimes3            # tiger3: GPUs only through -p cimes --qos=cimes-gpu
# 2 and 4 nodes with one L40S each, compared with the CPU references of job_1node.slurm.
module purge; module load julia/1.13.1 openmpi/cuda-12.6/gcc/4.1.6
export JULIA_PROJECT=$SLURM_SUBMIT_DIR/env             # submit from test/gpu
mkdir -p $SLURM_SUBMIT_DIR/../runs/gpu && cd $SLURM_SUBMIT_DIR/../runs/gpu
for c in ${CASES:-tgv3d duct channel}; do
  for n in 2 4; do
    srun -N $n -n $n julia $SLURM_SUBMIT_DIR/gpu_case.jl $c gpu l40s${n}node_$c > l40s${n}node_$c.log 2>&1
    julia $SLURM_SUBMIT_DIR/compare.jl ref_$c l40s${n}node_$c >> compare.txt 2>&1
  done
done
