# Push Pneumonia Detection to GitHub
$repoPath = "c:\Users\sudha\Downloads\pneumonia detection"
Set-Location $repoPath

# Configure git
git config --global user.email "dev@pneumonia-detection.local"
git config --global user.name "Pneumonia Detection"

# Show status
Write-Host "Current git status:"
git status --short

# Add all files
Write-Host "`nAdding files..."
git add .

Write-Host "`nStatus before commit:"
git status

# Commit
Write-Host "`nCreating commit..."
$commitMsg = "feat: Clinical AI Pneumonia Detection System with MobileNetV2 and Grad-CAM visualization"
git commit -m $commitMsg

# Push to GitHub
Write-Host "`nPushing to GitHub..."
git push -u origin main

Write-Host "`nDone! Project uploaded to GitHub."
git log --oneline
