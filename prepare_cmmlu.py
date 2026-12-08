"""Convert the public CMMLU archive to the local lm-eval dataset layout."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from datasets import Dataset, Features, Value
import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded cmmlu_v1_0_1.zip")
    parser.add_argument("output", type=Path, help="New dataset directory for CMMLU")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    protocol = Path(__file__).with_name("configs") / "benchmark.json"
    counts = {entry["dataset_name"]: entry["count"] for entry in json.loads(protocol.read_text())["entries"]
              if entry["benchmark"] == "cmmlu"}
    features = Features({key: Value("string") for key in ("Question", "A", "B", "C", "D", "Answer")})
    configs = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive, TemporaryDirectory(prefix=".cmmlu-", dir=args.output.parent) as staged:
        dataset_root = Path(staged)
        for subject, count in sorted(counts.items()):
            (dataset_root / subject).mkdir()
            files = []
            for split in ("dev", "test"):
                source = f"{split}/{subject}.csv"
                frame = pd.read_csv(io.BytesIO(archive.read(source)), index_col=0, encoding="utf-8")
                if set(frame.columns) != set(features) or not frame["Answer"].isin(list("ABCD")).all():
                    raise ValueError(f"Unexpected columns or answers in {source}")
                if split == "test" and len(frame) != count:
                    raise ValueError(f"Expected {count} rows in {source}, got {len(frame)}")
                path = f"{subject}/{split}.parquet"
                Dataset.from_list(frame.to_dict(orient="records"), features=features).to_parquet(dataset_root / path)
                files.append({"split": split, "path": path})
            configs.append({"config_name": subject, "data_files": files})
        metadata = {"license": "cc-by-nc-4.0", "configs": configs}
        (dataset_root / "README.md").write_text("---\n" + yaml.safe_dump(metadata, sort_keys=False) + "---\n",
                                               encoding="utf-8")
        dataset_root.rename(args.output)
    print(f"Prepared {len(counts)} CMMLU subjects in {args.output}")


if __name__ == "__main__":
    main()
