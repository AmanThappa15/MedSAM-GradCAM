Write-Host "=========================================="
Write-Host " MedSAM + Grad-CAM++ THYROID DEMONSTRATION"
Write-Host "=========================================="

$dataset = "C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k"
$checkpoint = "C:\Users\DELL\OneDrive\Desktop\MedSAM_Gradcam\MedSAM\work_dir\MedSAM\medsam_vit_b.pth"

$experiments = @(
    @{
        Name = "Training sample 0000"
        Image = "$dataset\trainval-image\0000.jpg"
        Mask = "$dataset\trainval-mask\0000.jpg"
        Output = ".\outputs\demo_train_0000.png"
    },
    @{
        Name = "Test sample 0004"
        Image = "$dataset\test-image\0004.jpg"
        Mask = "$dataset\test-mask\0004.jpg"
        Output = ".\outputs\demo_test_0004.png"
    }
)

New-Item -ItemType Directory -Force .\outputs | Out-Null

foreach ($experiment in $experiments) {
    Write-Host "`nRunning $($experiment.Name)..."

    conda run -n medsam python .\integration\medsam_gradcam.py `
        --image $experiment.Image `
        --mask $experiment.Mask `
        --checkpoint $checkpoint `
        --output $experiment.Output

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Experiment failed: $($experiment.Name)"
        exit 1
    }
}

Write-Host "`n=========================================="
Write-Host " BOTH THYROID EXPERIMENTS COMPLETED"
Write-Host "=========================================="

explorer .\outputs
