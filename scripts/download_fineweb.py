"""Download pre-tokenized FineWeb dataset from modded-nanogpt.

Downloads GPT-2 tokenized FineWeb-10B data from:
https://github.com/KellerJordan/modded-nanogpt

This uses pre-tokenized data from kjj0/fineweb10B-gpt2 on Hugging Face,
which saves significant startup time compared to tokenizing from scratch.

Reference: https://github.com/KellerJordan/modded-nanogpt/blob/master/data/cached_fineweb10B.py
"""

import argparse
from pathlib import Path


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Download pre-tokenized FineWeb-10B from modded-nanogpt'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/fineweb10B',
        help='Output directory for tokenized data (default: data/fineweb10B)',
    )
    parser.add_argument(
        '--num_chunks',
        type=int,
        default=103,
        help='Number of 100M-token chunks to download (default: 103 for full 10.3B tokens). '
             'Use smaller values for faster testing, e.g., 9 for 900M tokens.',
    )

    return parser.parse_args()


def download_fineweb(output_dir: str, num_chunks: int = 103):
    """Download pre-tokenized FineWeb-10B dataset from modded-nanogpt.

    Downloads from https://huggingface.co/datasets/kjj0/fineweb10B-gpt2
    which contains GPT-2 tokenized FineWeb data ready for training.

    Args:
        output_dir: Output directory for data files
        num_chunks: Number of 100M-token chunks to download (max 103)
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Error: huggingface_hub library not installed.")
        print("Install with: pip install huggingface_hub")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    repo_id = "kjj0/fineweb10B-gpt2"

    print("=" * 60)
    print("Downloading FineWeb-10B from modded-nanogpt")
    print("=" * 60)
    print(f"Source: https://huggingface.co/datasets/{repo_id}")
    print(f"Output: {output_dir}")
    print(f"Chunks: {num_chunks} (each chunk = 100M tokens)")
    print(f"Total tokens: {num_chunks * 100}M")
    print("=" * 60 + "\n")

    def get(fname):
        """Download a single file if not already present."""
        local_path = output_dir / fname
        if not local_path.exists():
            print(f"Downloading {fname}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type="dataset",
                local_dir=str(output_dir),
            )
        else:
            print(f"Already exists: {fname}")

    # Download validation file first
    print("\n[1/2] Downloading validation data...")
    get("fineweb_val_%06d.bin" % 0)

    # Download training chunks
    print(f"\n[2/2] Downloading {num_chunks} training chunks...")
    for i in range(1, num_chunks + 1):
        print(f"  [{i}/{num_chunks}] ", end="")
        get("fineweb_train_%06d.bin" % i)

    # Print summary
    train_files = list(output_dir.glob("fineweb_train_*.bin"))
    val_files = list(output_dir.glob("fineweb_val_*.bin"))

    total_size_mb = sum(f.stat().st_size for f in train_files + val_files) / (1024 ** 2)

    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)
    print(f"Training files: {len(train_files)}")
    print(f"Validation files: {len(val_files)}")
    print(f"Total size: {total_size_mb:.2f} MB")
    print(f"Total tokens: ~{len(train_files) * 100}M training + validation")
    print(f"Output directory: {output_dir}")
    print("=" * 60 + "\n")

    print("To use this data, set data_path in your config to:")
    print(f"  data_path: \"{output_dir}\"")


def main():
    """Main function."""
    args = parse_args()

    download_fineweb(
        output_dir=args.output_dir,
        num_chunks=args.num_chunks,
    )


if __name__ == '__main__':
    main()
