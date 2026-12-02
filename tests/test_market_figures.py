"""Verify that market freeze accepts readable PNG rasters."""

from struct import pack
from zlib import compress, crc32

import pytest

from finmath.market_evidence import _valid_figure

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PALETTE = b"\x00\x00\x00\xff\xff\xff"


def _chunk(kind: bytes, payload: bytes = b"") -> bytes:
    return pack(">I", len(payload)) + kind + payload + pack(">I", crc32(kind + payload))


def _header(
    width: int = 1, height: int = 1, depth: int = 8, color: int = 6, interlace: int = 0
) -> bytes:
    return _chunk(b"IHDR", pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace))


def _png(header: bytes, *chunks: bytes) -> bytes:
    return _SIGNATURE + header + b"".join(chunks) + _chunk(b"IEND")


def _image_data(scanlines: bytes) -> bytes:
    return _chunk(b"IDAT", compress(scanlines))


_RGBA = b"\x00\x11\x22\x33\xff"
_VALID_PNG = _png(_header(), _image_data(_RGBA))
_SPLIT_RGBA = compress(_RGBA)


@pytest.mark.parametrize(
    "data",
    [
        _VALID_PNG,
        _png(
            _header(),
            _chunk(b"tEXt", b"Title\x00Position"),
            _chunk(b"IDAT", _SPLIT_RGBA[:2]),
            _chunk(b"IDAT"),
            _chunk(b"IDAT", _SPLIT_RGBA[2:]),
        ),
        _png(_header(3, 1, 2, 3), _chunk(b"PLTE", _PALETTE), _image_data(b"\x00\x10")),
        _png(_header(1, 1, 16, 2), _image_data(b"\x04" + bytes(6))),
        # A 3x2 RGB Adam7 image has three 1-pixel rows followed by one 3-pixel row.
        _png(_header(3, 2, 8, 2, interlace=1), _image_data(bytes(3 * 4 + 10))),
        _png(_header(3, 1, 1, 0), _image_data(bytes(2))),
        _png(_header(1, 1, 8, 4), _image_data(bytes(3))),
    ],
    ids=[
        "rgba",
        "split-idat",
        "indexed",
        "rgb16",
        "adam7",
        "grayscale",
        "grayscale-alpha",
    ],
)
def test_market_figure_accepts_readable_png(data):
    assert _valid_figure("positions-and-trades.png", data)


@pytest.mark.parametrize(
    "data",
    [
        _VALID_PNG[:16],
        _VALID_PNG[:-12],
        _VALID_PNG[:-1] + bytes([_VALID_PNG[-1] ^ 1]),
        _VALID_PNG + b"trailing bytes",
        _png(_header()),
        _png(_header(), _chunk(b"IDAT", compress(_RGBA)[:-1])),
        _png(_header(), _image_data(_RGBA[:-1])),
        _png(_header(), _image_data(_RGBA + b"\x00")),
        _png(_header(), _image_data(b"\x05" + _RGBA[1:])),
        _png(_header(0), _image_data(_RGBA)),
        _png(_header(16_384, 16_384), _image_data(_RGBA)),
        _png(_header(1, 1, 4, 2), _image_data(_RGBA)),
        _png(_header(3, 1, 2, 3), _image_data(b"\x00\x10")),
        _png(
            _header(),
            _chunk(b"IDAT", _SPLIT_RGBA[:2]),
            _chunk(b"tEXt"),
            _chunk(b"IDAT", _SPLIT_RGBA[2:]),
        ),
        _png(_header(), _chunk(b"FAKE"), _image_data(_RGBA)),
    ],
    ids=[
        "review-ihdr-prefix",
        "missing-iend",
        "bad-crc",
        "after-iend",
        "missing-idat",
        "truncated-zlib",
        "short-raster",
        "overlong-raster",
        "bad-filter",
        "zero-dimension",
        "oversized-raster",
        "invalid-depth",
        "no-palette",
        "nonconsecutive-idat",
        "unknown-critical-chunk",
    ],
)
def test_market_figure_rejects_malformed_png(data):
    assert not _valid_figure("positions-and-trades.png", data)
