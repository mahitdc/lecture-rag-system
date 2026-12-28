from core.chunker import chunk_segments, chunk_text


def test_chunk_segments_empty():
    assert chunk_segments([]) == []


def test_chunk_segments_respects_max_words():
    segments = ["one two three", "four five", "six seven eight nine"]
    chunks = chunk_segments(segments, max_words=5)
    assert chunks == ["one two three four five", "six seven eight nine"]


def test_chunk_text_splits_long_input():
    long_text = " ".join(["lecture"] * 400)
    chunks = chunk_text(long_text)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
