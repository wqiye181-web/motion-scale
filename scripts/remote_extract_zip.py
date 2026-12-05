"""Extract selected files from a large remote ZIP using HTTP range reads."""

from __future__ import annotations

import argparse
import fnmatch
import io
import math
import shutil
from collections import OrderedDict
from pathlib import Path

import requests
from tqdm import tqdm


class HTTPRangeReader(io.RawIOBase):
    """Seekable, fixed-size HTTP file with a small block cache."""

    def __init__(self, url: str, block_size: int = 32 * 1024 * 1024, cache_blocks: int = 4):
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "motion-scale-range-reader/1.0"
        response = self.session.head(url, allow_redirects=True, timeout=60)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.pos = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self.pos = new_pos
        return self.pos

    def _get_block(self, block_idx: int) -> bytes:
        if block_idx in self.cache:
            data = self.cache.pop(block_idx)
            self.cache[block_idx] = data
            return data

        start = block_idx * self.block_size
        end = min(start + self.block_size, self.size) - 1
        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            allow_redirects=True,
            timeout=300,
        )
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(
                "Remote server did not honor byte ranges "
                f"(status={response.status_code})"
            )
        data = response.content
        expected = end - start + 1
        if len(data) != expected:
            raise RuntimeError(f"Bad range size: expected {expected}, got {len(data)}")
        self.cache[block_idx] = data
        while len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        chunks = []
        remaining = n
        while remaining:
            block_idx = self.pos // self.block_size
            block_offset = self.pos % self.block_size
            block = self._get_block(block_idx)
            take = min(remaining, len(block) - block_offset)
            chunks.append(block[block_offset : block_offset + take])
            self.pos += take
            remaining -= take
        return b"".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--patterns", nargs="+", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--pair-target-stride", type=int)
    parser.add_argument("--pair-window", type=int, default=20)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard index/count")

    args.destination.mkdir(parents=True, exist_ok=True)
    reader = HTTPRangeReader(args.url)
    import zipfile

    with zipfile.ZipFile(reader) as archive:
        def include_pair(info: zipfile.ZipInfo) -> bool:
            if args.pair_target_stride is None:
                return True
            if "flow3d_preprocessed/2d_tracks/" not in info.filename:
                return True
            fields = Path(info.filename).stem.split("_")
            if len(fields) != 4:
                return False
            query_idx, target_idx = int(fields[1]), int(fields[3])
            return (
                abs(target_idx - query_idx) <= args.pair_window
                or target_idx % args.pair_target_stride == 0
            )

        members = [
            info
            for info in archive.infolist()
            if not info.is_dir()
            and any(fnmatch.fnmatch(info.filename, pattern) for pattern in args.patterns)
            and include_pair(info)
        ]
        if not members:
            raise RuntimeError("No files matched the requested patterns")
        # The central directory is not guaranteed to follow local header order.
        # Sorting minimizes repeated range downloads on large archives.
        members.sort(key=lambda info: info.header_offset)
        if args.shard_count > 1:
            shard_size = math.ceil(len(members) / args.shard_count)
            start = args.shard_index * shard_size
            members = members[start : start + shard_size]
        print(f"selected {len(members)} files from {len(archive.infolist())} entries")
        for info in tqdm(members, desc="extracting remote ZIP"):
            relative = Path(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            output = args.destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() and output.stat().st_size == info.file_size:
                continue
            with archive.open(info) as src, open(output, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)


if __name__ == "__main__":
    main()
