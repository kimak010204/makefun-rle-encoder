"""Fastest run-length encoder.

Reads the only file in the input directory (one line of lowercase
letters) and writes its run-length encoding to the output directory:
aaabbc becomes a3b2c1, with the count always present.

Method: a big-integer XOR of the line with itself shifted by one byte
marks every run boundary at C speed (a zero byte where two neighbouring
letters are equal).  What happens next depends on the sampled density
of those zero bytes, which estimates the average run length:

- no zero bytes at all: every run has length 1, so the answer is the
  letters interleaved with '1's;
- medium density (average run roughly 1.3 to 2.9 letters): a tight byte
  loop with a precomputed letter+count pair cache wins, because it
  touches each byte once in Python but never builds per-run objects;
- otherwise: interleave the letters with the boundary marks and split
  on the boundary mark, giving one piece per run, then turn each piece
  into its letter+count pair through a cache keyed by the piece
  itself, so the per-run work happens inside C loops (split, map,
  join).

A single run is caught even earlier by a sampled gate plus one count.
"""

import os

# Translate table for the boundary mask: 0 (same letter continues the
# run) stays 0 as filler, anything else (a boundary) becomes 0xff.
MASK_TABLE = bytes(0 if i == 0 else 255 for i in range(256))


class PieceCache(dict):
    """Maps an interleaved run piece (letter, 0, letter, 0, ..., letter)
    to its encoding, e.g. b'a\\x00a\\x00a' -> b'a3'.  Only the distinct
    (letter, run length) pairs actually present ever get computed."""

    def __missing__(self, piece):
        pair = piece[:1] + str((len(piece) + 1) // 2).encode()
        self[piece] = pair
        return pair


def encode_tight(s):
    """Byte loop with a pair cache; best for medium run lengths."""
    pairs = [None] * 123
    for c in range(97, 123):
        pairs[c] = [bytes([c]) + str(ln).encode() for ln in range(21)]
    parts = []
    append = parts.append
    prev = s[0]
    count = 1
    for c in s[1:]:
        if c == prev:
            count += 1
        else:
            append(pairs[prev][count] if count <= 20
                   else bytes([prev]) + str(count).encode())
            prev = c
            count = 1
    append(pairs[prev][count] if count <= 20
           else bytes([prev]) + str(count).encode())
    return b"".join(parts)


def encode(s):
    n = len(s)
    if n > 8:
        # Single-run fast path, gated by cheap samples so the full
        # count scan only runs when it is likely to succeed.
        c = s[0]
        if c == s[-1] == s[n // 2] == s[n // 4] == s[3 * n // 4] \
                and s.count(s[:1]) == n:
            return s[:1] + str(n).encode()
    # Byte i of the mask is s[i] ^ s[i+1] (0 iff the run continues),
    # and the last byte is s[-1] itself, always a boundary.
    x = int.from_bytes(s, "little")
    mask = (x ^ (x >> 8)).to_bytes(n, "little")
    step = n // 4096 or 1
    sample = mask[::step]
    sample_zeros = sample.count(b"\x00")
    if sample_zeros == 0 and mask.count(b"\x00") == 0:
        # Every run has length 1: interleave letters with '1's.
        buf = bytearray(2 * n)
        buf[::2] = s
        buf[1::2] = b"1" * n
        return bytes(buf)
    if n > 20000 and 0.2 < sample_zeros / len(sample) < 0.65:
        return encode_tight(s)
    buf = bytearray(2 * n)
    buf[::2] = s
    buf[1::2] = mask.translate(MASK_TABLE)
    pieces = bytes(buf).split(b"\xff")
    pieces.pop()  # trailing empty piece after the final boundary
    return b"".join(map(PieceCache().__getitem__, pieces))


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    fd = os.open(input_dir + "/" + name, os.O_RDONLY)
    data = os.read(fd, 1_000_000)
    os.close(fd)
    result = encode(data.rstrip(b"\r\n"))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    fd = os.open(output_dir + "/" + out_name,
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    view = memoryview(result)
    while view:
        view = view[os.write(fd, view):]
    os.close(fd)


main()
