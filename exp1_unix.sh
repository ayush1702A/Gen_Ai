# Experiment No. 1: Practice of UNIX Basic and Advanced Commands

# 1. Workspace Setup & File Management
pwd                                     # Print current working directory
mkdir -p genai_project/data             # Create nested directories
cd genai_project                        # Navigate into project directory
touch train.py dataset.csv              # Create script and dataset files
ls -lh                                  # List files with human-readable sizes

# 2. Permissions & Text Filtering
chmod 755 train.py                      # Grant execute permission to owner
echo -e "id,label\n1,cat\n2,dog\n3,cat" > dataset.csv
grep "cat" dataset.csv                  # Filter rows matching 'cat'
wc -l dataset.csv                       # Count total lines in dataset

# 3. System Monitoring & Disk Check
ps aux | grep python | head -n 3        # Monitor active Python processes
df -h .                                 # Check available disk space
