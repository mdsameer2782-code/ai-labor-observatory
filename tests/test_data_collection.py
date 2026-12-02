import hashlib

from src.data_collection import calculate_checksum


def test_calculate_checksum(tmp_path):
    file_path = tmp_path / "sample.csv"

    content = b"occupation,employment\nEngineer,1000\n"

    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_checksum(file_path) == expected


def test_checksum_changes_when_content_changes(tmp_path):
    file_path = tmp_path / "sample.csv"

    file_path.write_text("first observation")
    first_checksum = calculate_checksum(file_path)

    file_path.write_text("second observation")
    second_checksum = calculate_checksum(file_path)

    assert first_checksum != second_checksum
