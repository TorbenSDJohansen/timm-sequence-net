# DARE DC-1 test

```
python train_mini.py --formatter legacy.dates_ddmyyyy --experiment DARE-DC-1 --output Z:\faellesmappe\tsdj\timmsn\dev-3.0 --input-size 3 160 352 --epochs 240 --data_dir Z:\data_cropouts\Labels\DARE --dataset death-certificates-1 --config ./cfgs/efficientnetv2_s.yaml --initial-log
```

# Double state setup (to mimic linking project)

## Normal run
```
python train_mini.py --formatter anyascii --experiment namefrst-1940-wy-vt --output Z:\faellesmappe\tsdj\timmsn\dev-3.0 --input-size 3 132 711 --epochs 10 -b 128 --data_dir T:/ --config ./cfgs/efficientnetv2_s.yaml --epochs 10 --warmup-epochs 1 --cooldown-epochs 0 --dataset storage/wy storage/vt --labels-subdir namefrst namefrst --initial-log
```

## Run with `prepare_data.py`
```
python prepare_data.py --output Z:\faellesmappe\tsdj\timmsn\dev-3.0\data  --data_dir T:/ --dataset storage/wy storage/vt --labels-subdir namefrst namefrst

python train_mini.py --formatter anyascii --experiment namefrst-1940-wy-vt-pdb --output Z:\faellesmappe\tsdj\timmsn\dev-3.0 --input-size 3 132 711 --epochs 10 -b 128 --data_dir Z:\faellesmappe\tsdj\timmsn\dev-3.0\data --dataset-structure prepared --config ./cfgs/efficientnetv2_s.yaml --epochs 10 --warmup-epochs 1 --cooldown-epochs 0
```

# All states

## First name
```
python prepare_data.py --output T:/data/train_arrays/1940/ --data_dir T:/ ^
--dataset storage/wy storage/wi storage/wv storage/wa storage/va storage/vt storage/ut storage/tx storage/tn storage/sd storage/sc storage/ri storage/pa storage/or storage/ok storage/oh storage/nd storage/nc storage/ny storage/nm storage/nj storage/nh storage/nv storage/ne storage/mt storage/mo storage/ms storage/mn storage/mi storage/ma storage/md storage/me storage/la storage/ky storage/ks storage/ia storage/in storage/il storage/id storage/ga storage/fl storage/dc storage/de storage/ct storage/co storage/ca storage/ar storage/az storage/al ^
--labels-subdir namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst

python train_mini.py --formatter anyascii --experiment namefrst-1940-db --output Z:/faellesmappe/tsdj/timmsn/dev-3.0 --input-size 3 132 711 --epochs 10 -b 128 --data_dir T:/data/train_arrays/1940/ --dataset-structure prepared --config ./cfgs/efficientnetv2_s.yaml --initial-checkpoint Z:\\datasets\rhode_island\\storage\\models\namefrst-eff-net-v2-mh\\last.pth.tar --warmup-epochs 1 --cooldown-epochs 0 --save-interval 5000 --eval-interval 25000

python train_mini.py --formatter anyascii --experiment namefrst-1940 --output Z:/faellesmappe/tsdj/timmsn/dev-3.0 --input-size 3 132 711 --epochs 10 -b 128 --data_dir T:/ --config ./cfgs/efficientnetv2_s.yaml --initial-checkpoint Z:\\datasets\rhode_island\\storage\\models\namefrst-eff-net-v2-mh\\last.pth.tar --initial-log --warmup-epochs 1 --cooldown-epochs 0 --save-interval 5000 --eval-interval 25000 ^
--dataset storage/wy storage/wi storage/wv storage/wa storage/va storage/vt storage/ut storage/tx storage/tn storage/sd storage/sc storage/ri storage/pa storage/or storage/ok storage/oh storage/nd storage/nc storage/ny storage/nm storage/nj storage/nh storage/nv storage/ne storage/mt storage/mo storage/ms storage/mn storage/mi storage/ma storage/md storage/me storage/la storage/ky storage/ks storage/ia storage/in storage/il storage/id storage/ga storage/fl storage/dc storage/de storage/ct storage/co storage/ca storage/ar storage/az storage/al ^
--labels-subdir namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst namefrst
```

## Last name

```
python prepare_data.py --output T:/data/train_arrays/1940/namelast/ --data_dir T:/ ^
--dataset storage/wy storage/wi storage/wv storage/wa storage/va storage/vt storage/ut storage/tx storage/tn storage/sd storage/sc storage/ri storage/pa storage/or storage/ok storage/oh storage/nd storage/nc storage/ny storage/nm storage/nj storage/nh storage/nv storage/ne storage/mt storage/mo storage/ms storage/mn storage/mi storage/ma storage/md storage/me storage/la storage/ky storage/ks storage/ia storage/in storage/il storage/id storage/ga storage/fl storage/dc storage/de storage/ct storage/co storage/ca storage/ar storage/az storage/al ^
--labels-subdir namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast namelast

python train_mini.py --formatter anyascii --experiment namelast-1940-db --output Z:/faellesmappe/tsdj/timmsn/dev-3.0 --input-size 3 132 711 --epochs 10 -b 128 --data_dir T:/data/train_arrays/1940/namelast/ --dataset-structure prepared --config ./cfgs/efficientnetv2_s.yaml --initial-checkpoint Z:\\datasets\rhode_island\\storage\\models\namelast-eff-net-v2-mh\\last.pth.tar --warmup-epochs 1 --cooldown-epochs 0 --save-interval 5000 --eval-interval 25000
```

# Transcribe all state

## First name

All states (one by one)
```
$folders = Get-ChildItem -Path 'T:\storage' -Directory

foreach ($folder in $folders) {
    if ($folder.Name -eq '1930') {
        Write-Host "Skipping folder: $($folder.FullName)"
        continue
    }

    # Get the state code from the folder name
    $stateName = $folder.Name

    # Construct the paths using the state name variable
    $inDir = "T:\storage\$stateName\minipics"
    $outDir = "T:\data\trancriptions\1940\namefrst\$stateName"

    Write-Host "Processing folder: $stateName"
    python predict.py --config Z:\faellesmappe\tsdj\timmsn\dev-3.0\namefrst-1940-db/args.yaml --checkpoint Z:\faellesmappe\tsdj\timmsn\dev-3.0\namefrst-1940-db/last.pth.tar --output `"$outDir`" -b 512 --predict-folders `"$inDir`" --predict-on-subfolders
}
```

## Last name

Test run, single state (WY)
```
python predict.py --config Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/args.yaml --checkpoint Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/last.pth.tar --output T:\data\trancriptions\1940\namelast\wy -b 512 --predict-folders T:\storage\wy\minipics --predict-on-subfolders
```

TEST run, All states (one by one), but just one name-1
```
$folders = Get-ChildItem -Path 'T:\storage' -Directory

foreach ($folder in $folders) {
    if ($folder.Name -eq '1930') {
        Write-Host "Skipping folder: $($folder.FullName)"
        continue
    }

    # Get the state code from the folder name
    $stateName = $folder.Name

    # Construct the paths using the state name variable
    $inDir = "T:\storage\$stateName\minipics\name-1"
    $outDir = "T:\data\trancriptions\1940\namelast\$stateName"

    Write-Host "Processing folder: $stateName"
    python predict.py --config Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/args.yaml --checkpoint Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/last.pth.tar --output `"$outDir`" -b 512 --predict-folders `"$inDir`"
}
```

All states (one by one)
```
$folders = Get-ChildItem -Path 'T:\storage' -Directory

foreach ($folder in $folders) {
    if ($folder.Name -eq '1930') {
        Write-Host "Skipping folder: $($folder.FullName)"
        continue
    }

    # Get the state code from the folder name
    $stateName = $folder.Name

    # Construct the paths using the state name variable
    $inDir = "T:\storage\$stateName\minipics"
    $outDir = "T:\data\trancriptions\1940\namelast\$stateName"

    Write-Host "Processing folder: $stateName"
    python predict.py --config Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/args.yaml --checkpoint Z:\faellesmappe\tsdj\timmsn\dev-3.0\namelast-1940-db/last.pth.tar --output `"$outDir`" -b 512 --predict-folders `"$inDir`" --predict-on-subfolders
}
```
