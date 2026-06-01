from __future__ import annotations

from pathlib import Path

from src.experiments import run_all


def main() -> None:
    root = Path(__file__).resolve().parent
    output_dir = root / "results"
    results = run_all(output_dir)
    print("Generated EM-GMM experiment outputs:")
    for name, rows in results.items():
        print(f"  {name}: {len(rows)} summary row(s)")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
