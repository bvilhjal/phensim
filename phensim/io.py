"""Minimal PLINK 1 binary writer for simulated data."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

__all__ = ["write_plink"]

_BED_MAGIC = b"\x6c\x1b\x01"
_PLINK_MAX_POSITION = 2**31 - 2

#: Standard textual PLINK chromosome labels (codes 23/24/25/26).
_CHROM_LABELS = {"X", "Y", "XY", "MT"}


def _plink_genotypes(G) -> tuple:
    """Whole-matrix check, then ``(G, missing)`` in ``G``'s own dtype.

    Called values must be exactly 0, 1 or 2; finite negative values and
    NaN are missing; infinities and non-numeric dtypes are rejected.
    """
    G = np.asarray(G)
    if G.ndim != 2 or not all(G.shape):
        raise ValueError("G must be a non-empty sample-major matrix")
    if np.iscomplexobj(G) or not (
        np.issubdtype(G.dtype, np.number) or G.dtype == np.bool_
    ):
        raise ValueError("G must be a real numeric dosage matrix")
    if np.issubdtype(G.dtype, np.integer) or G.dtype == np.bool_:
        # Integer and boolean matrices cannot hold infinities or NaN.
        missing = G < 0
        if np.any(G > 2):
            raise ValueError(
                "called genotypes must be 0, 1 or 2 (missing: negative or NaN)")
    else:
        if np.isinf(G).any():
            raise ValueError("genotypes must be finite (missing: negative or NaN)")
        missing = (G < 0) | np.isnan(G)
        if np.any(~missing & ~np.isin(G, (0, 1, 2))):
            raise ValueError(
                "called genotypes must be 0, 1 or 2 (missing: negative or NaN)")
    return G, missing


def _chromosome_token(value) -> str:
    """One PLINK chromosome token: a nonnegative integer code as text, or
    one of the standard textual labels."""
    if isinstance(value, str):
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("chromosome labels must not be empty or contain whitespace")
        if value.upper() in _CHROM_LABELS:
            return value.upper()
        if value.isdigit():
            return str(int(value))
        raise ValueError(f"unsupported chromosome label {value!r}")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("chromosome codes must be numeric or PLINK labels")
    if isinstance(value, (int, np.integer)):
        if value < 0:
            raise ValueError("chromosome codes must be nonnegative")
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value < 0 or value != np.floor(value):
            raise ValueError("chromosome codes must be nonnegative integers")
        return str(int(value))
    raise ValueError(f"unsupported chromosome value {value!r}")


def _plink_chromosomes(chromosome, m: int) -> list:
    """Per-variant chromosome labels normalized to PLINK text codes."""
    if chromosome is None:
        return ["1"] * m
    arr = np.asarray(chromosome)
    if arr.ndim != 1 or arr.shape[0] != m:
        raise ValueError("chromosome must be a 1-D array with one entry per variant")
    # Iterate the original sequence: np.asarray would stringify a mixed
    # list, losing the numeric/string distinction the labels rely on.
    return [_chromosome_token(value) for value in chromosome]


def _plink_positions(position, m: int) -> np.ndarray:
    """Per-variant base-pair positions normalized to int64."""
    if position is None:
        if m <= _PLINK_MAX_POSITION:
            return np.arange(1, m + 1, dtype=np.int64)
        raise ValueError(f"default base-pair values exceed {_PLINK_MAX_POSITION}")
    pos = np.asarray(position)
    if pos.ndim != 1 or pos.shape[0] != m:
        raise ValueError("position must be a 1-D array with one entry per variant")
    if not np.issubdtype(pos.dtype, np.number) or np.iscomplexobj(pos):
        raise ValueError("position must contain real numeric base-pair values")
    message = f"position must contain integral base-pair values in [0, {_PLINK_MAX_POSITION}]"
    if np.issubdtype(pos.dtype, np.floating):
        if np.any(pos != np.floor(pos)):
            raise ValueError(message)
        # A float32 comparison would round the upper bound up to 2**31.
        pos = np.asarray(pos, dtype=np.float64)
    if not np.all((pos >= 0) & (pos <= _PLINK_MAX_POSITION)):
        raise ValueError(message)
    return pos.astype(np.int64)


def _plink_sample_ids(sample_ids, n: int) -> list:
    """Sample ids as unique nonempty whitespace/control-free strings."""
    if sample_ids is None:
        return [f"S{i}" for i in range(n)]
    ids = list(sample_ids)
    if len(ids) != n:
        raise ValueError("sample_ids must have one entry per sample")
    out = []
    for sid in ids:
        if sid is None:
            raise ValueError("sample_ids must not contain None")
        text = str(sid)
        if (not text or not text.isprintable()
                or any(ch.isspace() for ch in text)):
            raise ValueError(
                "sample_ids must be nonempty strings without whitespace or "
                "control characters")
        if text == "0":
            raise ValueError("sample_ids must not contain the reserved PLINK IID '0'")
        out.append(text)
    if len(set(out)) != n:
        raise ValueError("sample_ids must be unique")
    return out


def _plink_variant_ids(chrom: list, pos) -> list:
    """``sim_<chr>_<pos>``; the k-th repeat of a position gets ``_<k>``.

    Chromosome tokens and positions contain no underscore, so a suffixed id
    can never equal an unsuffixed one: every id is unique.
    """
    seen = {}
    ids = []
    for c, p in zip(chrom, pos):
        base = f"sim_{c}_{p}"
        k = seen[base] = seen.get(base, 0) + 1
        ids.append(base if k == 1 else f"{base}_{k}")
    return ids


def _encode_bed(missing, G, n: int, m: int) -> bytes:
    """SNP-major BED payload: 2-bit codes 00/01/10/11 packed little-endian.

    Called dosages map through the uint8 LUT ``[0, 2, 3]`` (0 -> homozygote
    allele 1, 1 -> heterozygote, 2 -> homozygote allele 2) and missing
    calls to 1. Rows are zero-padded to a multiple of four samples so the
    padding bits of the final byte per variant stay zero.
    """
    codes = np.array([0, 2, 3], dtype=np.uint8)[
        np.where(missing, 0, G).astype(np.uint8)]
    codes[missing] = 1
    nbytes_row = (n + 3) // 4
    if n % 4:
        padded = np.zeros((nbytes_row * 4, m), dtype=np.uint8)
        padded[:n] = codes
        codes = padded
    packed = (
        codes.reshape(nbytes_row, 4, m)
        * np.array([1, 4, 16, 64], dtype=np.uint8)[None, :, None]
    ).sum(axis=1, dtype=np.uint8)
    return packed.T.tobytes()


def _file_present(path: Path) -> bool:
    """Distinguish a missing directory entry from an inaccessible one."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def write_plink(
    G: np.ndarray,
    prefix: str,
    chromosome=None,
    position=None,
    sample_ids=None,
    *,
    block_size=None,
) -> None:
    """Write sample-major dosages as a SNP-major .bed with .bim/.fam.

    Dosages count allele 2 (G in the BIM). Negative values and NaN are
    missing. PLINK 1.9 ``--score`` should name G as the scored allele;
    ``--recode A --recode-allele file`` reproduces these dosages when
    ``file`` lists each variant ID and G. Without an explicit counted
    allele, ``--recode A`` uses A1, which PLINK may change on loading.
    Called values must be 0, 1 or 2; fractional dosages cannot
    be represented by PLINK 1 binary hard calls. Chromosomes may be
    nonnegative integer codes (including 0) or the standard X/Y/XY/MT
    labels. PLINK 1.9 accepts base-pair positions from 0 (unknown) through
    2,147,483,646 and reserves the sample IID ``0``. Variant ids are ``sim_<chr>_<pos>``;
    the second and later variants at the same chromosome and position get
    ``_2``, ``_3``, ... appended, so ids stay unique for ``--extract`` and
    ``--score``. The writer stages all three files before replacing the
    destination files. It publishes the BED last and restores the previous
    files on publication failure when the filesystem permits recovery.
    Concurrent writers to one prefix are refused. Readers should open the
    three files after the write completes. An interrupted write or a failed
    rollback may leave backups in the staging directory.

    Encoding is tiled by variants: ``block_size`` defaults to at most
    256 columns and about one million calls per tile. This also supports
    memory-mapped input without a whole-matrix missing mask or BED payload.
    """
    G = np.asarray(G)
    if G.ndim != 2 or not all(G.shape):
        raise ValueError("G must be a non-empty sample-major matrix")
    n, m = G.shape
    from phensim.genotypes import _positive_int
    block_size = max(1, min(256, (1 << 20) // n)) if block_size is None else _positive_int("block_size", block_size)
    chrom = _plink_chromosomes(chromosome, m)
    pos = _plink_positions(position, m)
    sids = _plink_sample_ids(sample_ids, n)
    suffixes = (".bed", ".bim", ".fam")
    targets = [Path(f"{prefix}{suffix}") for suffix in suffixes]
    stage = Path(f"{prefix}.plink-write")
    stage.mkdir()
    keep_stage = False
    try:
        for path in targets:
            if path.exists() and not path.is_file() and not path.is_symlink():
                raise OSError(f"PLINK destination is not a regular file: {path}")
        with (stage / "new.fam").open("w") as fh:
            for s in sids:
                fh.write(f"0 {s} 0 0 0 -9\n")
        with (stage / "new.bim").open("w") as fh:
            for c, vid, p in zip(chrom, _plink_variant_ids(chrom, pos), pos):
                fh.write(f"{c} {vid} 0 {p} A G\n")
        with (stage / "new.bed").open("wb") as fh:
            fh.write(_BED_MAGIC)
            for start in range(0, m, block_size):
                tile, missing = _plink_genotypes(G[:, start:start + block_size])
                fh.write(_encode_bed(missing, tile, n, tile.shape[1]))

        files = [(target, stage / f"new{suffix}", stage / f"old{suffix}")
                 for target, suffix in zip(targets, suffixes)]
        try:
            for target, _, backup in files:
                if _file_present(target):
                    os.replace(target, backup)
            for target, staged, _ in reversed(files):
                os.replace(staged, target)
        except BaseException:
            try:
                # The staging directory shows which renames took effect
                # even if an interruption followed a successful rename.
                for target, staged, _ in files:
                    if not _file_present(staged):
                        target.unlink(missing_ok=True)
                for target, _, backup in reversed(files):
                    if _file_present(backup):
                        os.replace(backup, target)
            except BaseException as error:
                keep_stage = True
                raise OSError(f"PLINK rollback failed; recover files from {stage}") from error
            raise
    finally:
        if not keep_stage:
            shutil.rmtree(stage)
