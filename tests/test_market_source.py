"""The independently pinned cell payloads remain untrusted until their bytes are checked."""

import hashlib
import json

import pytest

from finmath.market_source import CELL_DIRECTORY, SOURCE_NAME, source_rows, write_market_source


def test_source_writer_publishes_only_complete_exports(tmp_path):
    output = tmp_path / "source"

    def interrupted():
        yield {"scenario_id": "first"}
        raise RuntimeError("interrupted export")

    with pytest.raises(RuntimeError, match="interrupted export"):
        write_market_source(output, {}, interrupted())
    assert not output.exists()
    with pytest.raises(ValueError, match="invalid source cell identifier"):
        write_market_source(output, {}, [{"scenario_id": "../outside"}])
    assert not output.exists()
    with pytest.raises(FileExistsError):
        write_market_source(output, {}, [{"scenario_id": "first"}] * 2)
    assert not output.exists()

    rows = [{"scenario_id": "first"}, {"scenario_id": "second"}]
    digest = write_market_source(output, {}, iter(rows))
    index_bytes = (output / SOURCE_NAME).read_bytes()
    assert hashlib.sha256(index_bytes).hexdigest() == digest
    assert list(source_rows(json.loads(index_bytes), output / CELL_DIRECTORY)) == rows
    with pytest.raises(FileExistsError):
        write_market_source(output, {}, rows)


@pytest.mark.parametrize(
    "damage", ["missing", "extra", "duplicate", "symlink", "wrong_id", "traversal"]
)
def test_source_index_requires_exact_regular_files(tmp_path, damage):
    output = tmp_path / "source"
    write_market_source(output, {}, [{"scenario_id": "first"}])
    index = json.loads((output / SOURCE_NAME).read_bytes())
    directory = output / CELL_DIRECTORY
    row = directory / "first.json"
    if damage == "missing":
        row.unlink()
    elif damage == "extra":
        (directory / "other.json").touch()
    elif damage == "duplicate":
        index["runs"].append(index["runs"][0])
    elif damage == "symlink":
        real = row.rename(tmp_path / "real")
        row.symlink_to(real)
    elif damage == "wrong_id":
        data = b'{"scenario_id":"other"}'
        row.write_bytes(data)
        index["runs"][0]["sha256"] = hashlib.sha256(data).hexdigest()
    else:
        index["runs"][0]["scenario_id"] = "../../real"
    with pytest.raises(ValueError):
        list(source_rows(index, directory))
