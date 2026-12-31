#!/bin/bash
#SBATCH --job-name=jns_scale_l40s
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=cimes
#SBATCH --qos=cimes-gpu
#SBATCH --time=01:30:00
#SBATCH --account=cimes3            # tiger3: GPUs only through -p cimes --qos=cimes-gpu
# Strong (256^3) and weak (256^3 per GPU) scaling on 1, 2, 4, 8, 16 nodes with one L40S each.
module purge; module load julia/1.13.1 openmpi/cuda-12.6/gcc/4.1.6
export JULIA_PROJECT=$SLURM_SUBMIT_DIR/env             # submit from test/gpu
mkdir -p $SLURM_SUBMIT_DIR/../runs/gpu && cd $SLURM_SUBMIT_DIR/../runs/gpu
for g in 1 2 4 8 16; do srun -N $g -n $g julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 256 256 strong >> scale_l40s.txt 2> scale_l40s_strong_$g.err; done
srun -N 1 -n 1 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 256 256 weak >> scale_l40s.txt 2> scale_l40s_weak_1.err
srun -N 2 -n 2 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 512 256 weak >> scale_l40s.txt 2> scale_l40s_weak_2.err
srun -N 4 -n 4 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 512 512 weak >> scale_l40s.txt 2> scale_l40s_weak_4.err
srun -N 8 -n 8 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 1024 512 weak >> scale_l40s.txt 2> scale_l40s_weak_8.err
srun -N 16 -n 16 julia $SLURM_SUBMIT_DIR/gpu_scaling.jl 256 1024 1024 weak >> scale_l40s.txt 2> scale_l40s_weak_16.err
