from pathlib import Path
import runpy
from g4bench.config import EngineConfig
from g4bench.datasets import dataset_path
from g4bench.speedbench import load_prepared
from g4bench.matrix import load_matrix, expand

def test_natural_recipe():
    # vLLM 0.33.0 _verify_in_chunks rejects adaptive verification.
    for depth in (4, 6):
        eng = EngineConfig.load(f"vllm-0.33.0-natural-k{depth}")
        assert "G4_ADAPT_VERIFY" not in eng.env
        assert f"[33,4096,{depth}]" in str(eng.raw["args"])
    seen = set()
    for split in ("train", "test"):
        name = "gsm-natural-" + split
        rows,_ = load_prepared(dataset_path(name))
        prompts = {r["prompt"] for r in rows}
        assert not prompts & seen and len(prompts) == len(rows)
        seen.update(prompts)
        for c in ([256] if split == "train" else [256, 512]):
            p, = expand(load_matrix(f"{name}-{c}"))
            assert not p.ignore_eos and p.num_prompts == len(rows) and p.conc == c

def test_natural_score():
    m = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/natural-score.py"))
    score = m["score"]
    assert score("Explanation\n#### 1,234.00", "1234", 40, "")[0]
    for text, length, error in [("#### 1234",1024,""),("#### 1234",8,"error"),
                                ("#### 1234\nno",20,""),("a "*65+"\n#### 1234",90,"")]:
        assert not score(text,"1234",length,error)[0]
    assert m["lower"](0,0,1024) > -.02 and m["lower"](0,30,1024) < -.02
