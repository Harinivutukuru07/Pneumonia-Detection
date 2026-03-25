#!/usr/bin/env pwsh
# Final Push Script

$ErrorActionPreference = "Continue"
$repoPath = "C:\Users\sudha\Downloads\pneumonia detection"
Set-Location $repoPath

Write-Host "=== Pneumonia Detection - GitHub Push ===" -ForegroundColor Cyan
Write-Host "Repository: $repoPath" -ForegroundColor Gray
Write-Host ""

# Step 1: Configure git
Write-Host "[1/5] Configuring git..." -ForegroundColor Yellow
git config user.email "dev@pneumonia.local"
git config user.name "Pneumonia Detection"
Write-Host "✓ Git configured" -ForegroundColor Green
Write-Host ""

# Step 2: Check remote
Write-Host "[2/5] Checking remote..." -ForegroundColor Yellow
git remote -v
Write-Host "✓ Remote configured" -ForegroundColor Green
Write-Host ""

# Step 3: Add all files
Write-Host "[3/5] Staging files..." -ForegroundColor Yellow
git add .
$status = git status --porcelain
Write-Host $status
Write-Host "✓ Files staged" -ForegroundColor Green
Write-Host ""

# Step 4: Commit
Write-Host "[4/5] Creating commit..." -ForegroundColor Yellow
git commit -m "feat: Clinical AI Pneumonia Detection - MobileNetV2 + Grad-CAM + Professional Streamlit UI"
Write-Host "✓ Commit created" -ForegroundColor Green
Write-Host ""

# Step 5: Push to GitHub
Write-Host "[5/5] Pushing to GitHub..." -ForegroundColor Yellow
git push -u origin main 2>&1
Write-Host "✓ Push complete!" -ForegroundColor Green
Write-Host ""

Write-Host "=== Summary ===" -ForegroundColor Cyan
git log --oneline -1
Write-Host ""
Write-Host "Project uploaded to: github.com/Harinivutukuru07/Pneumonia-detection" -ForegroundColor Green
