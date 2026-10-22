#!/usr/bin/env bash

set -u

BASE_URL="https://huggingface.co/datasets/imageomics/KABR/resolve/main/KABR/dataset/image"
DEST_DIR="KABR_files/dataset/image"

mkdir -p "$DEST_DIR"

download() {
    local file="$1"
    local output="$DEST_DIR/$file"

    echo
    echo "=========================================="
    echo "Downloading: $file"
    echo "=========================================="

    while true; do
        curl \
            --http1.1 \
            -L \
            -C - \
            --fail \
            --retry 10 \
            --retry-delay 5 \
            --retry-all-errors \
            --progress-bar \
            -o "$output" \
            "$BASE_URL/$file"

        status=$?

        if [ "$status" -eq 0 ]; then
            echo
            echo "✓ Finished: $file"
            break
        fi

        echo
        echo "Download interrupted for $file."
        echo "Retrying in 5 seconds..."
        sleep 5
    done
}

# MD5 files
download "giraffes_md5.txt"
download "zebras_grevys_md5.txt"
download "zebras_plains_md5.txt"

# Download Giraffe's samples
for part in aa ab ac ad; do
    download "giraffes_part_$part"
done

# Download Grevy's zebras samples
for part in aa ab ac ad ae af ag ah ai aj ak al am; do
    download "zebras_grevys_part_$part"
done

# Download Plains zebras samples
for part in aa ab ac ad ae af ag ah ai aj ak al; do
    download "zebras_plains_part_$part"
done

echo
echo "=========================================="
echo "ALL KABR FILES DOWNLOADED"
echo "=========================================="

du -sh "$DEST_DIR"