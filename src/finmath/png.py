"""Check the critical chunks and complete default raster of a PNG figure."""

from collections.abc import Iterator
from struct import unpack_from
from zlib import crc32, decompressobj
from zlib import error as ZlibError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Bound the inflated scanlines separately from the compressed file size.
_MAX_RASTER_BYTES = 128 << 20
_DEFLATE_INPUT_BLOCK = 16 << 10
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_ADAM7 = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _chunks(data: memoryview) -> Iterator[tuple[bytes, memoryview, int]]:
    offset = len(_SIGNATURE)
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError("truncated PNG chunk")
        length, kind = unpack_from(">I4s", data, offset)
        end = offset + 12 + length
        if length >= 2**31 or end > len(data) or not kind.isalpha():
            raise ValueError("invalid PNG chunk")
        if crc32(data[offset + 4 : end - 4]) != unpack_from(">I", data, end - 4)[0]:
            raise ValueError("invalid PNG chunk CRC")
        yield kind, data[offset + 8 : end - 4], end
        offset = end


def _scanline_layout(
    width: int, height: int, bits_per_pixel: int, interlace: int
) -> list[tuple[int, int]]:
    layout = []
    for left, top, dx, dy in _ADAM7 if interlace else ((0, 0, 1, 1),):
        if left < width and top < height:
            columns = (width - left + dx - 1) // dx
            rows = (height - top + dy - 1) // dy
            layout.append((rows, 1 + (columns * bits_per_pixel + 7) // 8))
    return layout


def _valid_scanline_filters(data: memoryview, layout: list[tuple[int, int]]) -> bool:
    start = 0
    for rows, stride in layout:
        end = start + rows * stride
        if max(data[start:end:stride]) > 4:
            return False
        start = end
    return True


def is_readable_png(data: bytes) -> bool:
    if not data.startswith(_SIGNATURE):
        return False
    try:
        chunks = _chunks(memoryview(data))
        kind, header, _ = next(chunks)
        if kind != b"IHDR" or len(header) != 13:
            return False
        width, height, depth, color, compression, filtering, interlace = unpack_from(
            ">IIBBBBB", header
        )
        if (
            not 0 < width < 2**31
            or not 0 < height < 2**31
            or depth not in _DEPTHS.get(color, ())
            or compression != 0
            or filtering != 0
            or interlace not in (0, 1)
        ):
            return False
        layout = _scanline_layout(width, height, depth * _CHANNELS[color], interlace)
        raster_size = sum(rows * stride for rows, stride in layout)
        if raster_size > _MAX_RASTER_BYTES:
            return False

        decoder = decompressobj()
        raster = bytearray()
        has_palette = seen_data = False
        previous = kind
        for kind, contents, end in chunks:
            if kind == b"PLTE":
                max_entries = 1 << depth if color == 3 else 256
                if (
                    has_palette
                    or seen_data
                    or color in (0, 4)
                    or len(contents) % 3
                    or not 0 < len(contents) <= 3 * max_entries
                ):
                    return False
                has_palette = True
            elif kind == b"IDAT":
                if (color == 3 and not has_palette) or (seen_data and previous != kind):
                    return False
                if decoder.eof and contents:
                    return False
                seen_data = True
                for start in range(0, len(contents), _DEFLATE_INPUT_BLOCK):
                    part = contents[start : start + _DEFLATE_INPUT_BLOCK]
                    raster.extend(decoder.decompress(part, raster_size + 1 - len(raster)))
                    if len(raster) > raster_size:
                        return False
                    # PNG decoders may ignore padding at the end of the last IDAT.
                    if decoder.eof:
                        break
            elif kind == b"IEND":
                return (
                    not contents
                    and end == len(data)
                    and decoder.eof
                    and len(raster) == raster_size
                    and _valid_scanline_filters(memoryview(raster), layout)
                )
            elif kind[:1].isupper():
                return False
            previous = kind
    except (StopIteration, ValueError, ZlibError):
        return False
    return False
