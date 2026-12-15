"""Bundle the trained U-Net files into one zip to share (for example on Google Drive).

Checkpoints are not committed to Git. FNO member 3 needs them for notebook 04, together
with the run records (.json) and training histories (.csv).

Usage (from the project folder):
    python scripts/package_unet_checkpoints.py                 # unet_seed42/43/44 (validation winner)
    python scripts/package_unet_checkpoints.py --label unet_base4
    python scripts/package_unet_checkpoints.py --out D:/share

The zip keeps the folder layout, so extracting it into the project folder puts every file
where notebook 04 expects it. MANIFEST.txt lists each file with its SHA-256 checksum.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

# project folder (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent
# the three training seeds used for the final runs
SEEDS = (42, 43, 44)


# checksum of a file, so the receiver can check nothing was damaged
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# collect the files for each seed and put them in one zip
def main():
    # options: which run name to pack and where to save the zip
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="unet", help='run name without the seed, e.g. "unet" or "unet_base4"')
    parser.add_argument("--out", default=str(ROOT / "results"), help="folder for the zip file")
    args = parser.parse_args()

    # Best-validation checkpoint, run record and history for each seed. The *_last.pt resume
    # files are not needed for evaluation and are left out.
    files = []
    for seed in SEEDS:
        name = f"{args.label}_seed{seed}"
        files += [Path("results/checkpoints") / f"{name}.pt",
                  Path("results/histories") / f"{name}.json",
                  Path("results/histories") / f"{name}.csv"]
    # stop with a clear message if any file is missing
    missing = [str(f) for f in files if not (ROOT / f).is_file()]
    if missing:
        sys.exit("Missing files (train first with notebook 02):\n  " + "\n  ".join(missing))

    # write the zip with a MANIFEST.txt of checksums
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{args.label}_checkpoints.zip"
    manifest = [f"{sha256(ROOT / f)}  {f.as_posix()}" for f in files]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(ROOT / f, f.as_posix())
        archive.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    size_mb = zip_path.stat().st_size / 1e6
    print(f"Wrote {zip_path} ({size_mb:.1f} MB, {len(files)} files)")
    print("Receiver: extract into the project folder, then check the checksums in MANIFEST.txt.")


if __name__ == "__main__":
    main()
