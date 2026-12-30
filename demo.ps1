Write-Host "===================================="
Write-Host " MedSAM + Grad-CAM++ DEMONSTRATION"
Write-Host "===================================="

conda run -n medsam python .\integration\medsam_gradcam.py `
    --image "C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\trainval-image\0000.jpg" `
    --mask "C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\trainval-mask\0000.jpg" `
    --checkpoint "C:\Users\DELL\OneDrive\Desktop\MedSAM_Gradcam\MedSAM\work_dir\MedSAM\medsam_vit_b.pth" `
    --output ".\outputs\gt_gradcam_0000.png"

if ($LASTEXITCODE -ne 0) {
    Write-Host "Demo failed."
    exit 1
}

Write-Host "DEMONSTRATION COMPLETED"
explorer .\outputs
