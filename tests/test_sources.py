import contextlib
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from swiftpy.sources import _PublicRedirect, iter_files, iter_hf


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_lazy_shards_utf8_newline_and_projection(self):
        first = self.write("one.txt", "\ufeffКіт\r\n\n猫".encode())
        def shards():
            yield first
            raise AssertionError("next shard was opened too early")
        with contextlib.closing(iter_files(shards(), columns=["text"])) as stream:
            self.assertEqual([next(stream)["text"] for _ in range(3)], ["Кіт", "", "猫"])
        js = self.write("two.jsonl", b'\n{"text":"x","drop":1}\n')
        self.assertEqual(list(iter_files((first, js), columns=("text",)))[-1], {"text":"x"})

    def test_jsonl_record_errors_and_utf8(self):
        for value in [b"[]", b"{bad", b"\xff", b'{"wrong":1}']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                list(iter_files(self.write("bad.jsonl", value), columns=["text"]))
        self.assertEqual(list(iter_files(self.write("empty.jsonl", b" \r\n"))), [])

    def test_limits_apply_to_uncompressed_bytes(self):
        path = self.write("bomb.txt.gz", gzip.compress(b"a" * 100000))
        with self.assertRaisesRegex(ValueError, "max_record_bytes"):
            next(iter_files(path, max_record_bytes=48))
        self.assertEqual(list(iter_files(self.write("exact.txt", b"a\nbc"), max_record_bytes=2)), [{"text":"a"},{"text":"bc"}])

    def test_csv_bom_quoted_comma_and_multiline(self):
        f = self.write("rows.csv.gz", gzip.compress('\ufefftext,id\r\n"a, b\r\nc",1\r\n'.encode()))
        self.assertEqual(list(iter_files(f)), [{"text":"a, b\r\nc","id":"1"}])
        f = self.write("many.csv", b'text\n"a\nb\nc\nd"\n')
        with self.assertRaisesRegex(ValueError, "max_record_bytes"):
            list(iter_files(f, max_record_bytes=6))
        for bad in [b'x,x\na,b\n', b'x,y\na\n', b'x\n"unclosed', b',x\na,b\n']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(iter_files(self.write("bad.csv",bad)))

    def test_missing_format_and_inputs(self):
        for limit in (True, 0, -1, 1 << 62):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                next(iter_files("a.txt", max_record_bytes=limit))
        for cols in ["text", [], ["t","t"], [""]]:
            with self.subTest(cols=cols), self.assertRaises(ValueError):
                next(iter_files("a.txt", columns=cols))
        with self.assertRaisesRegex(ValueError,"infer"):
            list(iter_files("archive.zip"))
        raw = self.write("rows.unknown", b"hello")
        self.assertEqual(list(iter_files(raw, format="txt")), [{"text":"hello"}])

    def test_public_https_stream_and_early_close(self):
        class ShortReads(io.BytesIO):
            def readline(self, size=-1):
                if not 0 <= size <= 101:
                    raise AssertionError("unbounded read")
                return super().readline(size)
        raw = ShortReads(b'{"x":3}\n{"x":4}\n')
        with mock.patch("swiftpy.sources.build_opener") as opener:
            opener.return_value.open.return_value = raw
            stream = iter_files("https://example.org/shard.jsonl", max_record_bytes=100)
            opener.assert_not_called()
            self.assertEqual(next(stream), {"x":3})
            stream.close()
            self.assertTrue(raw.closed)
            opener.return_value.open.assert_called_once_with("https://example.org/shard.jsonl", timeout=30)

    def test_no_plaintext_or_secret_urls(self):
        for addr in ["http://example.org/a.txt", "file:///tmp/a.txt", "ftp://example.org/a.txt",
                     "https://example.org/a.txt?secret", "https://user:secret@example.org/data.txt",
                     "https://example.org/data.txt#secret"]:
            with self.subTest(addr=addr), self.assertRaises(ValueError) as cm:
                next(iter_files(addr))
            self.assertNotIn("secret", str(cm.exception))
        for target in ["http://example.org/a", "https://user:secret@example.org", "file:///a.txt"]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                _PublicRedirect().redirect_request(None, None, 302, "", {}, target)
        with self.assertRaisesRegex(ValueError,"seekable"):
            next(iter_files("https://example.org/a.parquet"))

    def test_optional_import_failure_messages(self):
        with mock.patch.dict(sys.modules, {"datasets":None}):
            with self.assertRaisesRegex(ImportError, "'hf'"):
                next(iter_hf("example/data"))
        path = self.write("tiny.parquet", b"x")
        with mock.patch.dict(sys.modules, {"pyarrow.parquet":None}):
            with self.assertRaisesRegex(ImportError, "'parquet'"):
                next(iter_files(path))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Parquet extra not installed")
    def test_actual_parquet_stream_projection_and_row_cap(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = self.dir / "rows.parquet"
        pq.write_table(pa.table({"text": ["猫"]*70, "ignored": [1]*70}), path, row_group_size=13)
        self.assertEqual(list(iter_files(path, columns=["text"])), [{"text":"猫"}]*70)
        with self.assertRaisesRegex(ValueError,"exceeds"):
            next(iter_files(path, columns=["text"], max_record_bytes=1))
        with self.assertRaisesRegex(ValueError,"missing"):
            next(iter_files(path, columns=["wrong"]))

    def test_hf_contract_and_closure(self):
        class Data:
            def __init__(self):
                self.closed = False
                self.columns = None
            def select_columns(self, columns):
                self.columns = columns
                return self
            def __iter__(self):
                try:
                    yield {"text":"hey","ignored":1}
                finally:
                    self.closed = True
        data = Data()
        fake = types.SimpleNamespace(__version__="5.0.0", load_dataset=mock.Mock(return_value=data))
        with mock.patch.dict(sys.modules, {"datasets":fake}):
            rows = iter_hf("org/name", config="small", split="validation", revision="123", columns=["text"])
            fake.load_dataset.assert_not_called()
            self.assertEqual(next(rows), {"text":"hey"})
            self.assertEqual(data.columns, ["text"])
            fake.load_dataset.assert_called_once_with("org/name", name="small", split="validation",
                                                      revision="123", streaming=True, token=False)
            rows.close()
            self.assertTrue(data.closed)
        for bad in ["https://host/data", "../../name", "domain/name/path", "foo.py?token=BAD"]:
            with self.assertRaises(ValueError):
                next(iter_hf(bad))
        with mock.patch.dict(sys.modules, {"datasets":types.SimpleNamespace(__version__="3.6.0")}):
            with self.assertRaises(ImportError):
                next(iter_hf("org/name"))

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "HF extra not installed")
    def test_actual_hf_local_stream(self):
        data = self.dir / "fixture"
        data.mkdir()
        (data / "train.jsonl").write_text('{"text":"héllo","x":9}\n{"text":"二","x":10}', encoding="utf-8")
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE":"1"}):
            self.assertEqual(list(iter_hf(data, columns=["text"])), [{"text":"héllo"},{"text":"二"}])


if __name__ == "__main__":
    unittest.main()
