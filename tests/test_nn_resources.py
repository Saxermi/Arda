"""Convolution tiles and checkpoint-publishing optimizer updates."""

from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

import test_arda


class NnResourceTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_tiled_conv_respects_budget_forward_and_partial_tiles(self):
        self.run_code("""
        import nn
        import tensor as t
        import compute as c
        let x = t.zeros([1,12,12,2],"float64")
        let k = t.zeros([3,3,2,2],"float64")
        c.memory_budget(6000)
        try:
            nn.conv2d(x,k,nil,1,1)
        catch err:
            print(err["code"])
        let y = nn.conv2d_tiled(x,k,nil,1,1,5)
        print(t.shape(y),t.sum(y))
        try:
            nn.conv2d_tiled(x,k,nil,1,1,15)
        catch err:
            print(err["code"])
        """, "memory_budget\n[1, 12, 12, 2] 0\nmemory_budget", stress=True)

    def test_conv_derivative_products_and_saved_kernel_mutation(self):
        self.run_code("""
        import nn
        import ad
        import tensor as t
        let image = t.array([1,2,3,4,5,6,7,8,9],"float64",[1,3,3,1])
        let weights = t.array([1,-2,0.5,3],"float64",[2,2,1,1])
        let x = ad.variable(image)
        let w = ad.variable(weights)
        let direction = t.array([1,0,0,-1,0,1,0,0,0],"float64",[1,3,3,1])
        let a = nn.conv2d(x,w,nil,2,1)
        let b = nn.conv2d_tiled(x,w,nil,2,1,3)
        let fa = t.sum(a*a)
        let fb = t.sum(b*b)
        let jvp = ad.jvp(a,x,direction)-ad.jvp(b,x,direction)
        print(t.sum(jvp*jvp))
        let diff = ad.hvp(fa,x,direction)-ad.hvp(fb,x,direction)
        print(t.sum(diff*diff))
        t.put(weights,[0,0,0,0],3)
        try:
            ad.vjp(fb,x)
        catch err:
            print(err["code"])
        """, "0\n0\nmutation", stress=True)

    def invoke(self, root, source):
        script = root / "run.arda"
        script.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
        proc = subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root, text=True,
                              capture_output=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_streamed_optimizer_files_match_resident_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.invoke(root, """
                import nn
                import tensor as t
                let p = [t.array([1,2,3,4,5,6],"float64",[2,3]),t.array([1,-2,3],"float64")]
                let g = [p[0]*0.01,p[1]*0.0125]
                nn.save("sgd-expected",nn.sgd(p,g,0.02))
                nn.sgd_stream("sgd-actual",p,g,0.02,2)
                let a = nn.adam(p,g,nil,{"lr":0.01,"beta2":0.7})
                nn.save("adam-expected",a["parameters"],a["state"])
                nn.adam_stream("adam-actual",p,g,nil,{"lr":0.01,"beta2":0.7},4)
                let b = nn.adamw(p,g,nil,{"lr":0.03})
                nn.save("adamw-expected",b["parameters"],b["state"])
                nn.adamw_stream("adamw-actual",p,g,nil,{"lr":0.03},3)
                let mapped = nn.map_state("adamw-actual")
                let next = nn.adamw(b["parameters"],g,b["state"])
                nn.save("next-expected",next["parameters"],next["state"])
                nn.adamw_stream("adamw-actual",mapped["parameters"],g,mapped["state"],nil,1)
                let one = nn.map_state("adamw-actual")
                let diff = mapped["parameters"][1] - b["parameters"][1]
                print(mapped["state"]["step"],one["state"]["step"],t.sum(diff*diff))
                """)
            self.assertEqual(result, "1 2 0")
            for name in ("sgd", "adam"):
                self.assertEqual((root/f"{name}-actual").read_bytes(),
                                 (root/f"{name}-expected").read_bytes())
            self.assertEqual((root/"adamw-actual").read_bytes(), (root/"next-expected").read_bytes())

    def test_bounded_stream_and_late_failure_preserve_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.invoke(root, """
                import tensor as t
                let weights = t.zeros([1024],"float64")+1
                let gradients = weights*0.02
                t.save("w.atn",weights)
                t.save("g.atn",gradients)
                t.put(gradients,[1023],1e300)
                t.save("bad.atn",gradients)
                """)
            results = self.invoke(root, """
                import tensor as t
                import nn
                import compute as c
                let p = [t.mmap("w.atn")]
                let g = [t.mmap("g.atn")]
                c.memory_budget(96)
                try:
                    nn.adamw(p,g,nil)
                catch err:
                    print(err["code"])
                let run = nn.adamw_stream("model",p,g,nil,nil,4)
                print(run["workspace_bytes"],run["elements"])
                let saved = nn.map_state("model")
                print(c.memory_stats(saved["parameters"][0])["storage"],saved["state"]["step"])
                """)
            self.assertEqual(results, "memory_budget\n96 1024\nmapped 1")
            before = (root/"model").read_bytes()
            result = self.invoke(root, """
                import tensor as t
                import nn
                import compute as c
                let m = nn.map_state("model")
                let bad = [t.mmap("bad.atn")]
                c.memory_budget(96)
                try:
                    nn.adamw_stream("model",m["parameters"],bad,m["state"],nil,4)
                catch err:
                    print(err["code"])
                try:
                    nn.adamw_stream("model",m["parameters"],bad,m["state"],nil,4,16)
                catch err:
                    print(err["code"])
                print(c.memory_stats()["tensor_heap_bytes"],nn.map_state("model")["state"]["step"])
                """)
            self.assertEqual(result, "nonfinite\ndisk_budget\n0 1")
            self.assertEqual(before, (root/"model").read_bytes())
            self.assertEqual(list(root.glob("model.tmp.*")), [])
