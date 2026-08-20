"""
Ingest and profile s3://transvolt-mvp-bucket-ap-south-1/eka_raw_parsed_bms/

Credentials come from the boto3 default chain (~/.aws/credentials, env vars, or
an instance role). Nothing is hardcoded here -- run `aws configure` first.

    python s3_ingest.py                 # inventory only, no download
    python s3_ingest.py --download      # pull a sample and profile the schema
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from collections import defaultdict

import boto3
import pandas as pd
from botocore.exceptions import ClientError, NoCredentialsError

import paths

BUCKET = "transvolt-mvp-bucket-ap-south-1"
PREFIX = "eka_raw_parsed_bms/"
REGION = "ap-south-1"
LOCAL_DIR = paths.DATA_CACHE / "s3_sample"


def client():
    s3 = boto3.client("s3", region_name=REGION)
    try:
        boto3.client("sts", region_name=REGION).get_caller_identity()
    except NoCredentialsError:
        sys.exit("No AWS credentials found. Run `aws configure` (region ap-south-1) first.")
    except ClientError as e:
        print(f"[warn] sts denied ({e.response['Error']['Code']}) -- continuing", file=sys.stderr)
    return s3


def inventory(s3) -> pd.DataFrame:
    """Full listing. Paginated -- these buckets are usually far past 1000 keys."""
    rows = []
    token = None
    pages = 0
    while True:
        kw = dict(Bucket=BUCKET, Prefix=PREFIX, MaxKeys=1000)
        if token:
            kw["ContinuationToken"] = token
        try:
            r = s3.list_objects_v2(**kw)
        except ClientError as e:
            err = e.response["Error"]
            sys.exit(f"list_objects_v2 denied: {err['Code']} -- {err.get('Message','')}\n"
                     f"Need s3:ListBucket on {BUCKET} and s3:GetObject on {PREFIX}*")
        for o in r.get("Contents", []):
            rows.append({"key": o["Key"], "size": o["Size"], "modified": o["LastModified"]})
        pages += 1
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]
        if pages % 10 == 0:
            print(f"  ...{len(rows):,} keys", file=sys.stderr)

    return pd.DataFrame(rows)


def profile_layout(df: pd.DataFrame) -> None:
    print("=" * 68)
    print(f"s3://{BUCKET}/{PREFIX}")
    print("=" * 68)
    if df.empty:
        print("  prefix is empty")
        return
    print(f"  objects       : {len(df):,}")
    print(f"  total size    : {df['size'].sum()/1e9:.2f} GB")
    print(f"  modified span : {df.modified.min():%Y-%m-%d} -> {df.modified.max():%Y-%m-%d}")

    ext = df.key.str.rsplit(".", n=1).str[-1].value_counts()
    print(f"\n  file types    : {ext.head(8).to_dict()}")

    # Hive-style partitions, e.g. registration_number=.../date=...
    parts = defaultdict(set)
    for k in df.key.head(50_000):
        for seg in k[len(PREFIX):].split("/")[:-1]:
            if "=" in seg:
                a, b = seg.split("=", 1)
                parts[a].add(b)
    if parts:
        print("\n  partition keys:")
        for k, v in parts.items():
            sample = sorted(v)[:4]
            print(f"    {k:24s} {len(v):>6} values   e.g. {sample}")
    else:
        depth = df.key.str.count("/").max()
        print(f"\n  no hive partitions; max path depth {depth}")
        print("  sample keys:")
        for k in df.key.head(8):
            print(f"    {k}")

    print("\n  largest objects:")
    for _, r in df.nlargest(5, "size").iterrows():
        print(f"    {r['size']/1e6:>9.2f} MB  {r['key']}")


def _parse(body: bytes, key: str = "") -> pd.DataFrame | None:
    """Parse by MAGIC BYTES, not extension.

    Athena/Trino unload writes parquet with no file extension at all -- keys look
    like `20260806_104959_00079_gu66m_<uuid>`. Sniffing the header is the only
    reliable way to tell what these are.
    """
    try:
        if body[:4] == b"PAR1":
            return pd.read_parquet(io.BytesIO(body))
        if body[:4] == b"ORC\x00" or body[:3] == b"ORC":
            sys.exit("ORC format -- install pyorc or read via Athena")
        if body[:2] == b"\x1f\x8b":                      # gzip
            import gzip
            inner = gzip.decompress(body)
            return _parse(inner, key)
        if body[:1] in (b"{", b"["):
            return pd.read_json(io.BytesIO(body),
                                lines=body[:1] == b"{" and b"\n{" in body[:4096])
        if key.endswith((".csv", ".txt")) or b"," in body[:200]:
            return pd.read_csv(io.BytesIO(body))
        print(f"  unrecognised format; first bytes: {body[:60]!r}")
        return None
    except Exception as exc:
        print(f"  could not parse: {type(exc).__name__}: {exc}")
        return None


def sample_one(s3, df: pd.DataFrame) -> None:
    """Download the smallest non-empty object and describe its schema."""
    cand = df[df["size"] > 0].nsmallest(1, "size")
    if cand.empty:
        print("\nno non-empty objects to sample")
        return
    key = cand.iloc[0]["key"]
    print(f"\n=== sampling {key} ({cand.iloc[0]['size']/1e6:.2f} MB) ===")
    try:
        body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    except ClientError as e:
        print(f"  get_object denied: {e.response['Error']['Code']}")
        return

    os.makedirs(LOCAL_DIR, exist_ok=True)
    local = os.path.join(LOCAL_DIR, os.path.basename(key))
    with open(local, "wb") as f:
        f.write(body)
    print(f"  saved -> {local}")

    d = _parse(body, key)
    if d is None:
        return

    print(f"  shape  : {d.shape}")
    print(f"  columns: {list(d.columns)}")
    print("\n  dtypes / non-null / distinct:")
    for c in d.columns:
        print(f"    {str(c):34s} {str(d[c].dtype):10s} "
              f"nonnull={d[c].notna().sum():>7} nuniq={d[c].nunique():>7}")
    print("\n  head:")
    print(d.head(3).to_string())

    for c in d.columns:
        if "time" in str(c).lower() or "date" in str(c).lower():
            try:
                t = pd.to_datetime(d[c], errors="coerce", format="mixed")
                if t.notna().any():
                    print(f"\n  {c}: {t.min()} -> {t.max()}")
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="also fetch and profile one object")
    ap.add_argument("--save-inventory", default=str(paths.DATA_RAW / "s3_inventory.csv"))
    args = ap.parse_args()

    s3 = client()
    df = inventory(s3)
    profile_layout(df)

    if not df.empty:
        df.to_csv(args.save_inventory, index=False)
        print(f"\ninventory written to {args.save_inventory}")
    if args.download:
        sample_one(s3, df)


if __name__ == "__main__":
    main()
