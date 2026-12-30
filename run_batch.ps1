$imageFolder = "C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\test-image"
$maskFolder = "C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\test-mask"
$checkpoint = "C:\Users\DELL\OneDrive\Desktop\MedSAM_Gradcam\MedSAM\work_dir\MedSAM\medsam_vit_b.pth"

$images = Get-ChildItem $imageFolder -File | Sort-Object Name | Select-Object -First 10

foreach ($file in $images) {
    $mask = Join-Path $maskFolder $file.Name
    $output = ".\outputs\test_gradcam_$($file.BaseName).png"

    if (!(Test-Path $mask)) {
        Write-Host "Missing mask: $mask"
        continue
    }

    Write-Host "Processing $($file.Name)..."

    conda run -n medsam python .\integration\medsam_gradcam.py `
        --image $file.FullName `
        --mask $mask `
        --checkpoint $checkpoint `
        --output $output

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed on $($file.Name). Stopping."
        exit 1
    }
}

Write-Host "10-sample experiment finished."
explorer .\outputs
