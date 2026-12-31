#!/bin/bash
#SBATCH --job-name=jns_scale_h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200:8
#SBATCH --partition=cimes
#SBATCH --qos=cimes-gpu
#SBATCH --time=01:30:00
#SBATCH --account=cimes3            # tiger3: GPUs only through -p cimes --qos=cimes-gpu
# Strong (256^3) and weak (256^3 per GPU) scaling on 1, 2, 4, 8 H200 of one node.
module purge; module load julia/1.13.1 openmpi/cuda-12.6/gcc/4.1.6
export JULIA_PROJECT=$SLURM_SUBMIT_DIR/env             # submit from test/gpu
mkdir -p $SLURM_SUBMIT_DIR/../runs/gpu && cd $SLURM_SUBMIT_DIR/../runs/gpu
for g in 1 2 4 8; do srun -n $g julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 256 256 strong >> scale_h200.txt 2> scale_h200_strong_$g.err; done
srun -n 1 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 256 256 weak >> scale_h200.txt 2> scale_h200_weak_1.err
srun -n 2 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 512 256 weak >> scale_h200.txt 2> scale_h200_weak_2.err
srun -n 4 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 512 512 weak >> scale_h200.txt 2> scale_h200_weak_4.err
srun -n 8 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 1024 512 weak >> scale_h200.txt 2> scale_h200_weak_8.err
