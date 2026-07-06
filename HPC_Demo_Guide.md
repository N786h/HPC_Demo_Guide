# PARAM Shakti Supercomputer: Student Hands-on & DL Job Demonstration Guide

This guide is designed for B.Tech students to explore the high-performance computing (HPC) environment at IIT Kharagpur, navigate the cluster using basic Linux commands, and submit a deep learning job using the Slurm scheduler.

---

## 🚀 Part 1: Connecting to PARAM Shakti

To access the cluster, you must connect via **SSH (Secure Shell)** using your terminal (Linux/macOS) or PowerShell/Command Prompt (Windows).

### Connection Command
Replace `username` with your allocated roll number/HPC user account:
```bash
ssh username@paramshakti.iitkgp.ac.in
```
*Note: You must be connected to the IIT Kharagpur internal network (or campus VPN) to access the login nodes.*

---

## 📁 Part 2: Basic Linux Commands Reference

HPC clusters run on Linux (CentOS on PARAM Shakti). You must use the Command Line Interface (CLI) to navigate, manage files, and execute scripts.

### 1. Navigation & Path Finder
- `pwd`: Print Working Directory (shows where you are located on the cluster).
- `ls`: List files in the current folder.
  - `ls -l`: Detailed list (shows file sizes, owner, and read/write/execute permissions).
  - `ls -la`: Lists all files, including hidden configuration files (starting with `.`).
  - `ls -lh`: Displays file sizes in a human-readable format (e.g., KB, MB, GB).
- `cd [directory]`: Change directory.
  - `cd ~` or `cd`: Go back to your home directory (`/home/username`).
  - `cd ..`: Move up one folder level.
  - `cd /scratch/username`: Go directly to your high-performance scratch directory (use this for storing datasets and running jobs!).

### 2. Creating & Managing Directories
- `mkdir [folder_name]`: Create a new folder.
  - `mkdir -p projects/deep_learning`: Create nested folders.
- `cp [source] [destination]`: Copy a file.
  - `cp -r [source_folder] [destination_folder]`: Copy a folder recursively.
- `mv [source] [destination]`: Move or rename a file/folder.
- `rm [file]`: Remove (delete) a file. **Warning: Deletion is permanent on HPC clusters! There is no recycle bin.**
  - `rm -rf [folder]`: Recursively force-delete a folder and all its contents.

### 3. File Viewing & CLI Editors
- `cat [filename]`: Print the entire file content directly to your terminal.
- `less [filename]`: Read large log files interactively. Use arrow keys to scroll, type `/search_term` to search, and press `q` to exit.
- `nano [filename]`: A simple, user-friendly CLI text editor (highly recommended for beginners to edit Slurm scripts).
- `vi [filename]` or `vim [filename]`: An advanced, highly configurable CLI editor.

### 4. File Permissions & Execution
- `chmod +x script.sh`: Grant executable permission to a script.
- `chmod 755 script.sh`: Set standard read, write, and execute permissions.

---

## 🐍 Part 3: Python Conda Environment Setup

Before training deep learning models, you must initialize your custom Python environment.

1. **Load the system Conda module:**
   ```bash
   module load python/conda-python/3.7_new
   ```
2. **Create your virtual environment (e.g., named `dlenv`):**
   ```bash
   conda create -n dlenv python=3.7
   ```
3. **Activate the environment:**
   ```bash
   conda activate dlenv
   ```
4. **Install PyTorch or TensorFlow (GPU-compatible):**
   ```bash
   conda install pytorch torchvision cudatoolkit=10.2 -c pytorch
   ```

---

## 🧠 Part 4: Preparing the Deep Learning Script (`y10m.py`)

Create a python file named `y10m.py` using `nano y10m.py` and paste the following simple PyTorch demo script. This script builds a Convolutional Neural Network (CNN) and trains it on synthetic 2D data (simulating cervical cell classification):

```python
import torch
import torch.nn as nn
import torch.optim as optim
import time

print("=" * 55)
print("     PARAM Shakti Deep Learning Demonstration Job")
print("=" * 55)

# 1. Device Diagnostics (Verify GPU visibility)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Computing on Device : {device}")

if torch.cuda.is_available():
    print(f"Active GPU Model    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM Allocated      : {torch.cuda.memory_allocated(0)/(1024**2):.2f} MB")
else:
    print("Warning: CUDA is not available. Running job on CPU node.")

# 2. Define a Simple CNN
class CervicalClassifier(nn.Module):
    def __init__(self):
        super(CervicalClassifier, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),
            nn.Linear(128, 3)    # 3 Classes: Normal, Low-grade, High-grade lesions
        )

    def forward(self, x):
        return self.features(x)

# 3. Initialize Model
model = CervicalClassifier().to(device)
print("\n--- Model Architecture ---")
print(model)

# 4. Generate Synthetic Data (64 samples, 3 channels, 224x224 pixels)
inputs = torch.randn(64, 3, 224, 224).to(device)
labels = torch.randint(0, 3, (64,)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Training Loop
print("\n--- Starting Training Loop (10 Epochs) ---")
start_time = time.time()

for epoch in range(1, 11):
    model.train()
    optimizer.zero_grad()
    
    # Forward Pass
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    
    # Backward Pass & Optimize
    loss.backward()
    optimizer.step()
    
    print(f"Epoch [{epoch:02d}/10] | Loss: {loss.item():.6f}")

end_time = time.time()
elapsed = end_time - start_time

print("\n" + "=" * 55)
print("     Job Execution Completed Successfully!")
print(f"     Total Execution Time: {elapsed:.2f} seconds")
print("=" * 55)
```

---

## ⚙️ Part 5: Understanding the Slurm Job Script (`job.sh`)

To run the job on PARAM Shakti, you must submit it to the **Slurm scheduler** via a batch script. Write a file named `job.sh` containing the following job configuration:

```bash
#!/bin/bash
#SBATCH -J DL_Demo                       # Job name (--job-name)
#SBATCH -o output.txt                    # Name of stdout output file (--output)
#SBATCH -e error.txt                     # Name of stderr error file (--error)
#SBATCH --partition=gpu                  # Queue (--partition) name for GPU nodes
#SBATCH -n 1                             # Total Number of MPI tasks (1 for serial/single-node jobs)
#SBATCH -c 4                             # Number of CPU cores requested per task
#SBATCH --gres=gpu:1                     # Request 1 GPU card
#SBATCH --time=00:30:00                  # Maximum wall time of run (30 minutes)
#SBATCH --mem=16000                      # Minimum memory required per node in MB (16 GB)
#SBATCH --mail-user=your_email@iitkgp.ac.in  # Replace with your email for status notifications
#SBATCH --mail-type=ALL                  # Send mail for job events (START, END, FAIL)

# 1. Load the python Conda environment module
module load python/conda-python/3.7_new

# 2. Activate your custom environment (if applicable)
# conda activate dlenv

# 3. Path to the python script
script_path=y10m.py

# 4. Run the Python script
python $script_path
```

### Key Parameters Explained:
- `#SBATCH --partition=gpu`: Allocates your job to a compute node containing Tesla V100 GPU hardware.
- `#SBATCH --gres=gpu:1`: Specifically requests 1 physical GPU card.
- `#SBATCH --time=00:30:00`: Walltime (30 minutes). If your job exceeds this time, Slurm will automatically terminate it. **Keep this value as low as possible for quick queue scheduling!**
- `#SBATCH -o output.txt`: Directs all console outputs (`print` statements) to `output.txt`.

---

## 🛠️ Part 6: Submitting and Controlling Jobs

Once your files `y10m.py` and `job.sh` are ready inside your workspace:

### 1. Submit the Job
Use `sbatch` to send the script to the queue. Slurm will assign a unique **Job ID**:
```bash
sbatch job.sh
```
*Example Output:* `Submitted batch job 329182`

### 2. Monitor Job Status
Check if your job is pending (PD), running (R), or completing (CG) in the queue:
```bash
squeue -u username
```

### 3. Review the Output Logs
While the job is running or after it finishes, read your output log:
```bash
cat output.txt
```
To check for any potential errors, inspect the error file:
```bash
cat error.txt
```

### 4. Check Job Efficiency
To review how much memory and GPU resources your job actually consumed (helpful to prevent over-requesting):
```bash
seff [Job_ID]
```

### 5. Cancel a Job
If you notice a bug or need to terminate your running/queued job:
```bash
scancel [Job_ID]
```

---

## ⚠️ Important Best Practices for Students

1. **Never Run Heavy Computations on Login Nodes:** 
   - Login nodes are shared by hundreds of users. Running python models directly on them slows down the system for everyone. Always use `sbatch` to send computations to compute nodes.
2. **Use Scratch Storage `/scratch/$USER` for Large Data:**
   - Your home directory has a strict storage quota (e.g., 20 GB). Use the high-performance `/scratch/` storage to extract datasets (like ImageNet or DIC microscopic images) and write large checkpoints.
3. **Accurately Request Walltime:**
   - Do not request 72 hours if your job only runs for 1 hour. Lower walltimes are much easier for Slurm to fit into resource schedules (backfilling), reducing queue wait times.
