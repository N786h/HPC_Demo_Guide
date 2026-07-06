#!/bin/bash
#SBATCH -J DL_Demo                       # Job name (--job-name)
#SBATCH -o output.txt                    # Name of stdout output file (--output)
#SBATCH -e error.txt                     # Name of stderr error file (--error)
#SBATCH --partition=gpu                  # Queue (--partition) name for GPU nodes
#SBATCH -n 1                             # Total Number of MPI tasks (--ntasks, 1 for serial/single-node jobs)
#SBATCH -c 4                             # Number of CPU cores requested per task (--cpus-per-task)
#SBATCH --gres=gpu:1                     # Request 1 GPU (--gres)
#SBATCH --time=00:30:00                  # Maximum wall time of run (30 minutes for quick testing)
#SBATCH --mem=16000                      # Minimum memory required per node in MB (16 GB)
#SBATCH --mail-user=nazeer@kgpian.iitkgp.ac.in  # User's email ID for job status info
#SBATCH --mail-type=ALL                  # Send mail for all job events (START, END, FAIL)

# =====================================================================
# PARAM Shakti Slurm Job Submission Script
# =====================================================================

# 1. Load the necessary environment modules
module load python/conda-python/3.7_new
# Optional: Load specific CUDA library if running custom C++ extensions
# module load cuda/10.1

# 2. Activate Conda Environment (if you have created one, e.g., dlenv)
# source activate dlenv

# 3. Set the path to the Python script
script_path=y10m.py

# 4. Run the Python script
python $script_path
