"""Executable tests for streaming byte targets, memory-bounded iteration and real training."""
from dataclasses import replace
import json
import os
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from swiftpy.data import StreamConfig, stream_batches, train_stream
from swiftpy import Swift, AdamW

class Training(unittest.TestCase):
    def test_masks_and_padding(self):
        cfg = StreamConfig(mode="pair", seq_len=64, batch_size=2, input_field="input")
        rows = [{"prompt":"q", "input":"", "reply":"ї"}, {"prompt":"p", "input":"ctx", "reply":"так"}]
        b, = stream_batches(rows, cfg)
        self.assertEqual(b.rows, 2)
        width = len(b.x) // 2
        for i, (prefix, reply) in enumerate([("U:q\nA:", "ї"), ("U:p\nctx\nA:", "так")]):
            raw = (prefix + reply + "\n").encode()
            s = slice(i * width, (i+1) * width)
            self.assertEqual(b.x[s], raw[:-1].ljust(width,b"\0"))
            self.assertEqual(b.y[s], raw[1:].ljust(width,b"\0"))
            self.assertEqual(bytes(y for y,m in zip(b.y[s],b.mask[s]) if m), (reply+"\n").encode())
    def test_chat_targets_over_boundaries(self):
        turns = [{"role":r,"content":v} for r,v in [
            ("system","не навчай"), ("user","що?"), ("assistant","так"),("user","ще"),("assistant","ok!")]]
        for width in [1, 2, 5, 1024]:
            bs = stream_batches([{"messages":turns}], StreamConfig(mode="chat",batch_size=1,seq_len=width))
            targets = b"".join(bytes(y for y,m in zip(b.y,b.mask) if m) for b in bs)
            self.assertEqual(targets, "так\nok!\n".encode())
    def test_text_windows_partial_and_independence(self):
        cfg = StreamConfig(seq_len=4,batch_size=1)
        def pairs(inp):
            return [(x,y) for b in stream_batches(inp,cfg) for x,y,m in zip(b.x,b.y,b.mask) if m]
        self.assertEqual(pairs(["abcdef","","ż"]), pairs(["abcdef"]) + pairs(["ż"]))
        self.assertEqual(list(stream_batches(["", {"text": ""}],cfg)),[])
        self.assertEqual(bytes(y for x,y in pairs(["abcdef","ż"])), "abcdef\nż\n".encode())
        self.assertEqual([b.rows for b in stream_batches(["a","b","c"],replace(cfg,batch_size=2))],[2,1])
    def test_bounded_source_and_close(self):
        seen, closed = [], []
        def records():
            try:
                for i in range(100000000):
                    seen.append(i)
                    yield {"text":str(i)}
            finally:
                closed.append(True)
        class Sink:
            def train_step(self,x,y,mask,opt,*,batch):
                return 1.
        result = train_stream(Sink(),None,records(),steps=2,config=StreamConfig(batch_size=2,shuffle_buffer=3))
        self.assertEqual(result["updates"],2)
        self.assertEqual(len(seen),7)
        self.assertEqual(closed,[True])
    def test_seed_repeatable_and_no_drop(self):
        cfg = StreamConfig(batch_size=1,shuffle_buffer=9)
        xs = [f"record {i}" for i in range(45)]
        def order(c):return [b.y for b in stream_batches(xs,c)]
        baseline = order(replace(cfg,shuffle_buffer=0))
        self.assertCountEqual(baseline,order(cfg))
        self.assertEqual(order(cfg),order(cfg))
        self.assertNotEqual(order(cfg),order(replace(cfg,seed=523)))
    def test_limits_and_errors(self):
        for opts in [dict(seq_len=0),dict(shuffle_buffer=-1),dict(mode="guess"),dict(batch_size=257),
                     dict(max_record_bytes=True),dict(seq_len=4096,shuffle_buffer=65536)]:
            with self.assertRaises(ValueError):StreamConfig(**opts)
        for rec,cfg in [([{"wrong":"secret text"}],StreamConfig()),(["\ud800"],StreamConfig()),
                        (["ΩΩ"],StreamConfig(max_record_bytes=4)),
                        ([{"messages":[{"role":"user","content":"x"}]}],StreamConfig(mode="chat")),
                        ([{"messages":[{"role":"assistant","content":"y"}]}],StreamConfig(mode="chat"))]:
            with self.assertRaisesRegex(ValueError,"record 1:"):list(stream_batches(rec,cfg))
        with self.assertRaisesRegex(ValueError,"empty"):train_stream(object(),None,iter(()),steps=1)
        with self.assertRaises(TypeError):list(stream_batches("one record"))
    def test_python_train(self):
        model = Swift(seed=19)
        opt = AdamW(model)
        s = train_stream(model,opt,(str(i) for i in range(6)),steps=2,config=StreamConfig(batch_size=2))
        self.assertEqual(s["updates"],2)
        self.assertEqual(opt.steps,2)
        self.assertEqual(s["scored_bytes"],8)

class CLI(unittest.TestCase):
    def runcli(self,*args,ok=True):
        proc=subprocess.run([sys.executable,"-S","-m","swiftpy.train_stream",*map(str,args)],capture_output=True,text=True)
        if ok:
            self.assertEqual(proc.returncode,0,proc.stderr)
            return json.loads(proc.stdout)
        self.assertNotEqual(proc.returncode,0)
        return proc.stderr
    def test_replay_equivalence_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);src=d/"x.jsonl"
            def write(prefix="r"):
                src.write_text("".join(json.dumps({"text":prefix+str(i)})+"\n" for i in range(24)))
            write()
            args=("--files",src,"--shuffle-buffer",4,"--seq-len",16,"--batch-size",2)
            full,first,resumed = [d/(x+".spw") for x in ("full","first","resumed")]
            self.assertEqual(self.runcli(*args,"--steps",5,"--output",full)["total_updates"],5)
            self.runcli(*args,"--steps",2,"--output",first)
            self.assertEqual(self.runcli(*args,"--steps",3,"--resume",first,"--output",resumed)["updates"],3)
            self.assertEqual(full.read_bytes(),resumed.read_bytes())
            self.assertEqual(Path(str(full)+".stream.json").read_bytes(),Path(str(resumed)+".stream.json").read_bytes())
            self.assertIn("new output",self.runcli(*args,"--steps",1,"--output",first,ok=False))
            write("changed")
            nextfile=d/"never.spw"
            self.assertIn("replay differs",self.runcli(*args,"--steps",1,"--resume",first,"--output",nextfile,ok=False))
            self.assertFalse(nextfile.exists())
            with first.open("ab") as f:f.write(b"x")
            self.assertIn("digest differs",self.runcli(*args,"--steps",1,"--resume",first,"--output",nextfile,ok=False))
    @unittest.skipUnless(find_spec("datasets"), "optional Hugging Face datasets not installed")
    def test_real_hf_dataset_cli_trains(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            local = d / "corpus"
            local.mkdir()
            (local / "train.jsonl").write_text(
                '{"instruction":"q","answer":"a"}\n{"instruction":"q2","answer":"z"}\n',encoding="utf-8")
            output = d / "hf.spw"
            args = [sys.executable,"-m","swiftpy.train_stream","--hf-dir",str(local),
                    "--mode","pair","--prompt-field","instruction","--reply-field","answer",
                    "--batch-size","1","--steps","2","--output",str(output)]
            env = dict(os.environ,HF_DATASETS_OFFLINE="1",HF_HUB_OFFLINE="1",
                       HF_HOME=str(d / "hf-cache"),HF_DATASETS_CACHE=str(d / "hf-cache" / "datasets"))
            proc = subprocess.run(args,env=env,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["total_scored_bytes"],4)
            self.assertEqual(Swift.restore(output)[1].steps,2)
    def test_empty_and_early_eof(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); f=d/"rows.txt"; ck=d/"m.spw"; f.write_text("")
            args=("--files",f,"--steps",99999)
            self.assertIn("empty",self.runcli(*args,"--output",ck,ok=False))
            self.assertFalse(ck.exists())
            f.write_text("one\ntwo\n")
            self.assertEqual(self.runcli(*args,"--output",ck)["updates"],1)
            out=d/"none.spw"
            self.assertIn("exhausted",self.runcli(*args,"--resume",ck,"--output",out,ok=False))
            self.assertFalse(out.exists())

if __name__ == "__main__":
    unittest.main()
