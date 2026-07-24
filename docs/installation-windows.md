# SLIDE-x MLOps - Windows Installation Guide

**Complete guide for installing and running SLIDE-x MLOps on Windows 10/11**

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation Steps](#installation-steps)
3. [Starting the Platform](#starting-the-platform)
4. [Using PowerShell Commands](#using-powershell-commands)
5. [Common Workflows](#common-workflows)
6. [Troubleshooting](#troubleshooting)
7. [Windows-Specific Notes](#windows-specific-notes)

---

## Prerequisites

### Required Software

Before starting, ensure you have the following installed on your Windows machine:

#### 1. **Docker Desktop for Windows**

Docker Desktop is required to run all services (Airflow, MLflow, MinIO, etc.)

**Download**: https://www.docker.com/products/docker-desktop/

**System Requirements**:
- Windows 10 64-bit: Pro, Enterprise, or Education (Build 19041 or higher)
- Windows 11 64-bit: Any edition
- WSL 2 feature enabled
- Hyper-V enabled
- 8 GB RAM minimum (16 GB recommended)
- 50 GB free disk space

**Installation Steps**:
1. Download Docker Desktop installer
2. Run the installer (DockerDesktop.exe)
3. Follow the installation wizard
4. **Important**: When prompted, ensure "Use WSL 2 instead of Hyper-V" is checked
5. Restart your computer when installation completes
6. Launch Docker Desktop from the Start menu
7. Accept the Docker Subscription Service Agreement
8. Verify installation:
   ```powershell
   docker --version
   docker-compose --version
   ```

#### 2. **Git for Windows**

Git is needed to clone the repository.

**Download**: https://git-scm.com/download/win

**Installation Steps**:
1. Download Git installer (64-bit)
2. Run the installer
3. Use default settings (recommended)
4. Verify installation:
   ```powershell
   git --version
   ```

#### 3. **PowerShell 5.1 or higher**

PowerShell comes pre-installed with Windows 10/11.

**Verify Version**:
```powershell
$PSVersionTable.PSVersion
```

Should show version 5.1 or higher.

**Optional: Install PowerShell 7** (Recommended)
- Download: https://github.com/PowerShell/PowerShell/releases
- PowerShell 7 has better cross-platform support and performance

#### 4. **Text Editor** (Optional but Recommended)

Choose one:
- **VS Code**: https://code.visualstudio.com/ (Recommended)
- **Notepad++**: https://notepad-plus-plus.org/
- **Sublime Text**: https://www.sublimetext.com/

---

## Installation Steps

### Step 1: Clone the Repository

Open **PowerShell** as Administrator (Right-click PowerShell → Run as Administrator):

```powershell
# Navigate to your desired directory
cd C:\Users\$env:USERNAME\Desktop

# Clone the repository
git clone <repository-url> SLIDE-x-MLOps
cd SLIDE-x-MLOps
```

**Expected Directory Structure**:
```
C:\Users\<YourName>\Desktop\SLIDE-x-MLOps\
├── docker-compose.yml
├── commands.ps1
├── Makefile (for Linux/Mac)
├── README.md
├── README_WINDOWS.md (this file)
├── APPROACH.md
├── CLAUDE.md
├── docker/
├── src/
├── repos/
│   ├── SLIDE-x/
│   └── SLIDE-x-ML/
├── orchestration/
└── infrastructure/
```

### Step 2: Configure Docker Desktop

1. **Open Docker Desktop** from the Start menu

2. **Settings → Resources**:
   - **CPUs**: Allocate at least 4 CPUs (6-8 recommended)
   - **Memory**: Allocate at least 8 GB (12-16 GB recommended)
   - **Disk image size**: At least 50 GB

3. **Settings → Docker Engine**:
   Ensure this configuration is present:
   ```json
   {
     "builder": {
       "gc": {
         "defaultKeepStorage": "20GB",
         "enabled": true
       }
     },
     "experimental": false
   }
   ```

4. **Click "Apply & Restart"**

### Step 3: Configure Execution Policy (IMPORTANT!)

PowerShell scripts require permission to run. Open **PowerShell as Administrator**:

```powershell
# Check current policy
Get-ExecutionPolicy

# If it shows "Restricted", change it:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Type 'Y' and press Enter to confirm
```

**What this does**: Allows locally created PowerShell scripts (like `commands.ps1`) to run.

### Step 4: Verify Installation

```powershell
# Verify Docker is running
docker ps

# Should show empty list or running containers (no errors)

# Test Docker Compose
docker-compose version

# Should show version 2.x or higher
```

If you see errors, make sure Docker Desktop is running (check system tray).

---

## Starting the Platform

### Quick Start (Automated)

```powershell
# Navigate to project directory
cd C:\Users\$env:USERNAME\Desktop\SLIDE-x-MLOps

# Build all Docker images (first time only, takes 10-20 minutes)
.\commands.ps1 build

# Start all services
.\commands.ps1 up

# Wait 2-3 minutes for services to initialize

# Check service health
.\commands.ps1 health
```

**Expected Output**:
```
Checking service health...
{"status":"healthy"}
{"status":"healthy"}
PONG
```

### Verify Services Are Running

Open your web browser and visit:

| Service | URL | Credentials |
|---------|-----|-------------|
| **API Documentation** | http://localhost:8000/docs | - |
| **Airflow** | http://localhost:8081 | airflow / airflow |
| **MLflow** | http://localhost:5000 | - |
| **MinIO Console** | http://localhost:9001 | minioadmin / minioadmin |

If all pages load successfully, **you're ready to go!** 🎉

---

## Using PowerShell Commands

### Command Format

The `commands.ps1` script provides a simplified interface to Docker commands.

**Basic Syntax**:
```powershell
.\commands.ps1 <target> [parameters]
```

**Examples**:
```powershell
# Simple command
.\commands.ps1 up

# Command with parameters
.\commands.ps1 slidex-ml-train -ISA arm -TARGET_METRIC clockCycles

# Command with custom CMD
.\commands.ps1 slidex-ml -CMD "list-models"
```

### Available Commands

#### Infrastructure Commands

```powershell
# Show help and list all commands
.\commands.ps1 help

# Build Docker images
.\commands.ps1 build

# Start all services
.\commands.ps1 up

# Stop all services
.\commands.ps1 down

# Restart all services
.\commands.ps1 restart

# View logs (all services)
.\commands.ps1 logs

# View logs (specific service)
.\commands.ps1 logs-api
.\commands.ps1 logs-airflow

# Clean up (removes volumes and containers)
.\commands.ps1 clean
```

#### Development Commands

```powershell
# Start only infrastructure services (for local development)
.\commands.ps1 dev

# Run tests
.\commands.ps1 test

# Run linters
.\commands.ps1 lint

# Format code
.\commands.ps1 format
```

#### Data Pipeline Commands

```powershell
# Ingest data
.\commands.ps1 ingest

# Train model for specific ISA
.\commands.ps1 train -ISA arm -MODEL xgboost

# Promote model to staging
.\commands.ps1 promote -ISA arm -STAGE staging

# Promote model to production
.\commands.ps1 promote -ISA arm -STAGE production

# Run full pipeline
.\commands.ps1 pipeline -ISA arm
```

#### SLIDE-x-ML Specific Commands

```powershell
# Run custom slidex-ml command
.\commands.ps1 slidex-ml -CMD "list-models"
.\commands.ps1 slidex-ml -CMD "list-targets arm"
.\commands.ps1 slidex-ml -CMD "train-all arm"
.\commands.ps1 slidex-ml -CMD "evaluate-all arm"

# Ingest data for specific ISA
.\commands.ps1 slidex-ml-ingest -ISA arm

# Train single target
.\commands.ps1 slidex-ml-train -ISA arm -TARGET_METRIC clockCycles

# Train all targets for ISA (5 models for ARM)
.\commands.ps1 slidex-ml -CMD "train-all arm"

# Evaluate single target
.\commands.ps1 slidex-ml-evaluate -ISA arm -TARGET_METRIC clockCycles

# Evaluate all targets for ISA
.\commands.ps1 slidex-ml -CMD "evaluate-all arm"

# Run full pipeline (all targets)
.\commands.ps1 slidex-ml-pipeline -ISA arm -TARGET_METRIC clockCycles

# List registered models
.\commands.ps1 slidex-ml-list
```

#### Simulation Commands

```powershell
# Run SLIDE-x simulation (generates CSV data)
.\commands.ps1 simulate
```

#### Database Commands

```powershell
# Open PostgreSQL shell
.\commands.ps1 db-shell

# Run database migrations
.\commands.ps1 db-migrate
```

#### Health Check Commands

```powershell
# Check service health
.\commands.ps1 health
```

---

## Common Workflows

### Workflow 1: First-Time Setup and Training

Complete end-to-end workflow for new users:

```powershell
# 1. Build images (first time only)
.\commands.ps1 build

# 2. Start all services
.\commands.ps1 up

# Wait 2-3 minutes for services to start

# 3. Verify services are running
.\commands.ps1 health

# 4. (Optional) Run SLIDE-x simulation to generate data
.\commands.ps1 simulate

# 5. Run the complete ML pipeline for ARM (trains all 5 targets)
.\commands.ps1 slidex-ml -CMD "run-pipeline arm /app/data/raw"

# This will:
# - Ingest CSV data
# - Clean and validate
# - Engineer features
# - Split data (train/val/test)
# - Train 35+ models for EACH of 5 targets (total: 5 best models)
# - Register models in MLflow

# 6. Check results in MLflow
# Open browser: http://localhost:5000

# 7. View trained models
.\commands.ps1 slidex-ml-list
```

**Expected Duration**: 1-2 hours (depending on data size)

### Workflow 2: Train Specific Target

Train models for a single target only:

```powershell
# Start services (if not already running)
.\commands.ps1 up

# Train only clockCycles target for ARM
.\commands.ps1 slidex-ml-train -ISA arm -TARGET_METRIC clockCycles

# Evaluate the model
.\commands.ps1 slidex-ml-evaluate -ISA arm -TARGET_METRIC clockCycles

# If satisfied, promote to production
.\commands.ps1 slidex-ml -CMD "promote arm --target clockCycles 1 --stage Production"
```

**Expected Duration**: 15-30 minutes

### Workflow 3: Train All Targets for an ISA

Train all 5 models for ARM at once:

```powershell
# Start services
.\commands.ps1 up

# Train all targets (creates 5 models)
.\commands.ps1 slidex-ml -CMD "train-all arm"

# Evaluate all targets
.\commands.ps1 slidex-ml -CMD "evaluate-all arm"

# List all registered models
.\commands.ps1 slidex-ml-list
```

**Expected Duration**: 1-2 hours

### Workflow 4: Compare Multiple ISAs

Train and compare all software ISAs:

```powershell
# Train all 5 SW ISAs (25 models total)
.\commands.ps1 slidex-ml -CMD "train-all arm"
.\commands.ps1 slidex-ml -CMD "train-all atmega"
.\commands.ps1 slidex-ml -CMD "train-all leon3"
.\commands.ps1 slidex-ml -CMD "train-all riscv"
.\commands.ps1 slidex-ml -CMD "train-all thumb"

# View comparison in MLflow UI
# Open: http://localhost:5000
```

### Workflow 5: Use Trained Model for Predictions

Generate predictions with a trained model:

```powershell
# Prepare input CSV file (same features as training)
# Example: C:\Users\YourName\Desktop\features.csv

# Generate predictions
.\commands.ps1 slidex-ml -CMD "predict arm --target clockCycles C:\path\to\features.csv"

# Output will show predictions for each sample
```

### Workflow 6: Daily Development Workflow

Typical workflow for ongoing development:

```powershell
# Morning: Start services
.\commands.ps1 up

# Check health
.\commands.ps1 health

# Work on code...

# Run tests after changes
.\commands.ps1 test

# Format code
.\commands.ps1 format

# Run linters
.\commands.ps1 lint

# View logs if something goes wrong
.\commands.ps1 logs-api

# Evening: Stop services
.\commands.ps1 down
```

---

## Troubleshooting

### Issue 1: "Cannot run script - Execution policy"

**Error Message**:
```
.\commands.ps1 : File C:\...\commands.ps1 cannot be loaded because running scripts is disabled on this system.
```

**Solution**:
```powershell
# Run PowerShell as Administrator
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Type 'Y' to confirm
```

### Issue 2: Docker Desktop Not Running

**Error Message**:
```
error during connect: This error may indicate that the docker daemon is not running.
```

**Solution**:
1. Open Docker Desktop from Start menu
2. Wait for Docker to start (whale icon in system tray)
3. Retry your command

### Issue 3: Port Already in Use

**Error Message**:
```
Error: bind: address already in use
```

**Solution**:
```powershell
# Find process using the port (e.g., 8000)
netstat -ano | findstr :8000

# Kill the process (replace 1234 with actual PID)
taskkill /PID 1234 /F

# Or stop conflicting services and restart
.\commands.ps1 down
.\commands.ps1 up
```

### Issue 4: Out of Disk Space

**Error Message**:
```
no space left on device
```

**Solution**:
```powershell
# Clean up Docker system
.\commands.ps1 clean

# Prune everything (WARNING: removes all unused containers/images)
docker system prune -a --volumes

# Free up space in Docker Desktop:
# Settings → Resources → Disk image size → Clean / Purge data
```

### Issue 5: Containers Exit Immediately

**Check Logs**:
```powershell
# View logs for specific service
.\commands.ps1 logs-api
.\commands.ps1 logs-airflow

# Or view all logs
docker-compose logs
```

**Common Causes**:
- Insufficient memory allocated to Docker
- Port conflicts
- Configuration errors in `.env` file

**Solution**:
1. Increase Docker memory: Settings → Resources → Memory (8+ GB)
2. Check for port conflicts (see Issue 3)
3. Verify `.env` file exists and is correctly formatted

### Issue 6: Slow Performance

**Symptoms**:
- Services take a long time to start
- Commands are very slow
- High CPU/disk usage

**Solutions**:

1. **Allocate More Resources**:
   - Docker Desktop → Settings → Resources
   - Increase CPUs to 6-8
   - Increase Memory to 12-16 GB

2. **Enable WSL 2 Backend** (if not already):
   - Docker Desktop → Settings → General
   - Check "Use the WSL 2 based engine"
   - Restart Docker Desktop

3. **Disable Antivirus Scanning** for Docker directories:
   - Add exclusions in Windows Security:
     - `C:\Program Files\Docker`
     - `C:\ProgramData\Docker`
     - Your project directory

4. **Use SSD for Docker Data**:
   - Docker Desktop → Settings → Resources → Advanced
   - Change disk image location to SSD

### Issue 7: MinIO Not Accessible

**Symptoms**:
- Cannot access http://localhost:9001
- MinIO container keeps restarting

**Solution**:
```powershell
# Check MinIO container status
docker-compose ps minio

# View MinIO logs
docker-compose logs minio

# If MinIO data is corrupted, reset it:
.\commands.ps1 down
docker volume rm slidex-mlops_minio-data
.\commands.ps1 up
```

### Issue 8: Airflow Not Starting

**Symptoms**:
- Cannot access http://localhost:8081
- Airflow shows "unhealthy" in logs

**Solution**:
```powershell
# Check Airflow logs
.\commands.ps1 logs-airflow

# Common fix: Initialize Airflow database
docker-compose exec airflow airflow db init

# Create admin user (if doesn't exist)
docker-compose exec airflow airflow users create `
    --username airflow `
    --password airflow `
    --firstname Admin `
    --lastname User `
    --role Admin `
    --email admin@example.com
```

### Issue 9: Permission Denied Errors

**Error Message**:
```
Permission denied: '/app/data/...'
```

**Solution**:

This is usually a Windows file permission issue with Docker volumes.

```powershell
# Option 1: Reset Docker Desktop
# Docker Desktop → Troubleshoot → Reset to factory defaults

# Option 2: Share the drive
# Docker Desktop → Settings → Resources → File Sharing
# Add your project directory: C:\Users\...\SLIDE-x-MLOps

# Option 3: Use WSL 2 and move project to Linux filesystem
# (Advanced users only)
```

### Issue 10: Network Issues

**Error Message**:
```
Could not connect to network 'slidex-mlops_default'
```

**Solution**:
```powershell
# Remove old networks
docker network prune

# Restart Docker Desktop
# System tray → Right-click Docker icon → Restart

# Restart services
.\commands.ps1 down
.\commands.ps1 up
```

---

## Windows-Specific Notes

### File Paths

Windows uses backslashes (`\`) while Docker uses forward slashes (`/`).

**When specifying paths**:
- **Outside containers** (PowerShell): `C:\Users\YourName\Desktop\data.csv`
- **Inside containers** (Docker): `/app/data/data.csv`

**Example**:
```powershell
# Wrong (will not work):
.\commands.ps1 slidex-ml -CMD "predict arm --target clockCycles C:\Users\...\features.csv"

# Correct (copy file to project first):
Copy-Item C:\Users\...\features.csv -Destination .\data\
.\commands.ps1 slidex-ml -CMD "predict arm --target clockCycles /app/data/features.csv"
```

### Line Endings

Windows uses `CRLF` (`\r\n`) while Linux uses `LF` (`\n`).

**Git Configuration** (recommended):
```powershell
# Configure Git to handle line endings automatically
git config --global core.autocrlf true
```

**If you get "bad interpreter" errors**:
```powershell
# Install dos2unix via Git Bash or WSL
# Convert files:
dos2unix commands.ps1
```

### Environment Variables

**Setting environment variables** for Docker:

1. Create `.env` file in project root (if it doesn't exist):
   ```powershell
   Copy-Item .env.example -Destination .env
   ```

2. Edit `.env` with Notepad or VS Code:
   ```
   POSTGRES_USER=mlops
   POSTGRES_PASSWORD=mlops
   MINIO_ACCESS_KEY=minioadmin
   MINIO_SECRET_KEY=minioadmin
   ```

3. Restart services:
   ```powershell
   .\commands.ps1 restart
   ```

### WSL 2 vs Hyper-V

**Recommended**: WSL 2 backend (faster, better integration)

**To check which backend Docker is using**:
1. Open Docker Desktop
2. Settings → General
3. Look for "Use the WSL 2 based engine"

**If using WSL 2**:
- Docker performance is much better
- You can access project files from WSL: `/mnt/c/Users/.../SLIDE-x-MLOps`

### Firewall and Antivirus

Windows Defender or other antivirus software may block Docker operations.

**Add Exclusions** (Windows Security):
1. Windows Security → Virus & threat protection → Manage settings
2. Scroll down to "Exclusions" → Add or remove exclusions
3. Add these folders:
   - `C:\Program Files\Docker`
   - `C:\ProgramData\Docker`
   - `C:\Users\<YourName>\.docker`
   - Your project directory

### PowerShell vs CMD

**Use PowerShell** (not Command Prompt):
- `commands.ps1` is a PowerShell script
- PowerShell has better Docker integration
- PowerShell supports advanced scripting

**To open PowerShell**:
- Search "PowerShell" in Start menu
- Or: Shift + Right-click in folder → "Open PowerShell window here"

### Running as Administrator

Some commands may require Administrator privileges.

**To run PowerShell as Admin**:
1. Search "PowerShell" in Start menu
2. Right-click → "Run as Administrator"
3. Navigate to project: `cd C:\Users\...\SLIDE-x-MLOps`
4. Run commands: `.\commands.ps1 up`

---

## Quick Reference Card

### Essential Commands

```powershell
# SETUP (first time)
.\commands.ps1 build                                    # Build images
.\commands.ps1 up                                       # Start services
.\commands.ps1 health                                   # Check health

# DAILY USE
.\commands.ps1 up                                       # Start
.\commands.ps1 down                                     # Stop
.\commands.ps1 logs                                     # View logs

# SIMULATION
.\commands.ps1 simulate                                 # Generate data

# TRAINING
.\commands.ps1 slidex-ml-train -ISA arm -TARGET_METRIC clockCycles     # Single target
.\commands.ps1 slidex-ml -CMD "train-all arm"                          # All targets

# EVALUATION
.\commands.ps1 slidex-ml-evaluate -ISA arm -TARGET_METRIC clockCycles  # Single target
.\commands.ps1 slidex-ml -CMD "evaluate-all arm"                       # All targets

# MANAGEMENT
.\commands.ps1 slidex-ml-list                           # List models
.\commands.ps1 slidex-ml -CMD "list-targets arm"        # List targets

# TROUBLESHOOTING
.\commands.ps1 logs-api                                 # API logs
.\commands.ps1 logs-airflow                             # Airflow logs
.\commands.ps1 clean                                    # Clean up
```

### Service URLs

| Service | URL | Login |
|---------|-----|-------|
| API Docs | http://localhost:8000/docs | - |
| Airflow | http://localhost:8081 | airflow / airflow |
| MLflow | http://localhost:5000 | - |
| MinIO | http://localhost:9001 | minioadmin / minioadmin |

### Getting Help

```powershell
# Show all commands
.\commands.ps1 help

# Docker status
docker ps

# Docker logs
docker-compose logs -f <service-name>

# Docker stats (resource usage)
docker stats
```

---

## Additional Resources

- **Main README**: [`../README.md`](../README.md) - General project overview and reproduction workflow
- **Technical approach**: [`architecture/approach.md`](architecture/approach.md) - Detailed architecture and workflows
- **Full testing / reproduction guide**: [`reproducibility/testing-guide.md`](reproducibility/testing-guide.md)
- **Docker Documentation**: https://docs.docker.com/desktop/windows/
- **PowerShell Documentation**: https://docs.microsoft.com/en-us/powershell/

---

## Support

If you encounter issues not covered in this guide:

1. Check the logs: `.\commands.ps1 logs`
2. Search for the error message online
3. Check Docker Desktop status and resource allocation
4. Restart Docker Desktop and try again
5. Report issues with detailed logs and system information

---

**Last Updated**: February 2026
**Version**: 0.3.0

**Happy Training!** 🚀
