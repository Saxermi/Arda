"""Public nn training, persistence and memory contracts."""

import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import test_arda


class NnTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_stable_log_softmax_labels_and_metrics(self):
        self.run_code("""
        import nn
        import ad
        import tensor as t
        let raw = t.array([10000,9999,-10000,10000],"float64",[2,2])
        let x = ad.variable(raw)
        let p = nn.softmax(x)
        let y = t.array([0,1],"int64")
        let loss = nn.cross_entropy(x,y)
        ad.backward(loss)
        print(t.tolist(t.sum(ad.value(p),1)),nn.accuracy(x,y))
        print(ad.value(loss) > 0.15 and ad.value(loss) < 0.16)
        print(t.at(ad.grad(x),[1,0]),t.at(ad.grad(x),[1,1]))
        try:
            nn.cross_entropy(x,t.array([0,2],"int64"))
        catch err:
            print(err["code"])
        try:
            nn.mse(raw,t.zeros([2],"float64"))
        catch err:
            print(err["code"])
        print(nn.accuracy(t.zeros([1,2],"float64"),t.array([0],"int32")))
        """, "[1, 1] 1\nnae\n0 0\ndomain\nshape\n1", stress=True)

    def test_uneven_batch_accumulation_and_checkpoint(self):
        self.run_code("""
        import nn
        import ad
        import tensor as t
        let data = t.array([1,2,3,4,5],"float64",[5,1])
        let target = data*2
        let p = [t.zeros([1,1],"float64")]
        let micro = nn.parameters(p)
        for batch in nn.batches(data,target,2):
            nn.backward(nn.mse(nn.linear(batch[0],micro[0]),batch[1]),micro,t.shape(batch[0])[0])
        let full = nn.parameters(p)
        nn.backward(nn.mse(nn.linear(data,full[0]),target),full)
        print(t.tolist(nn.gradients(micro)[0]),t.tolist(nn.gradients(full)[0]))
        print(t.tolist(nn.sgd(p,nn.gradients(micro),0.25)[0]),t.tolist(p[0]))
        nn.zero_grad(micro)
        print(ad.grad(micro[0]))
        let x = ad.variable(t.array([-1,0,2],"float64"))
        let y = nn.relu(x)
        let r = nn.checkpoint(y*y,x)
        collect()
        ad.backward(t.sum(r))
        print(t.tolist(ad.grad(x)))
        """, "[[-44]] [[-44]]\n[[11]] [[0]]\nmun\n[0, 0, 4]", stress=True)

    def test_adamw_state_is_functional_and_restores_exactly(self):
        self.run_code("""
        import nn
        import tensor as t
        let p = [t.array([1,-2],"float64",[1,2]),t.array([-1],"float64")]
        let g = [t.array([0.2,-0.5],"float64",[1,2]),t.array([0.3],"float64")]
        let first = nn.adamw(p,g,nil,{"lr":0.07,"weight_decay":0.1,"beta1":0.6})
        nn.save("state",first["parameters"],first["state"],512)
        let loaded = nn.load("state",512)
        let a = nn.adamw(first["parameters"],g,first["state"])
        let b = nn.adamw(loaded["parameters"],g,loaded["state"])
        print(a["state"]["step"],t.sum(a["parameters"][0]-b["parameters"][0]),
              t.sum(a["state"]["first_moment"][1]-b["state"]["first_moment"][1]))
        print(t.tolist(p[0]),loaded["state"]["options"]["beta1"])
        try:
            nn.save("state",p,nil,2)
        catch err:
            print(err["code"])
        print(nn.load("state")["state"]["step"])
        try:
            nn.load("state",2)
        catch err:
            print(err["code"])
        try:
            nn.adam(p,g,loaded["state"])
        catch err:
            print(err["code"])
        try:
            nn.adamw(p,g,loaded["state"],{"beta1":0.99})
        catch err:
            print(err["code"])
        nn.save("model",p)
        print(t.tolist(nn.load("model")["parameters"][1]),nn.load("model")["state"])
        """, "2 0 0\n[[1, -2]] 0.6\ndisk_budget\n1\ndisk_budget\nnn_state\ndomain\n[-1] mun",
                      stress=True)

    def test_corrupt_checkpoint_is_rejected_in_a_new_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "checkpoint.arda"
            state = root / "model.ckp"

            def invoke(source):
                script.write_text(source, encoding="utf-8")
                return subprocess.run([test_arda.BIN, "--gc-stress", script], cwd=root,
                                      capture_output=True, text=True, timeout=20)

            saved = invoke('import nn\nimport tensor as t\nnn.save("model.ckp",[t.zeros([2],"float64")+1])\n')
            self.assertEqual(saved.returncode, 0, saved.stderr)
            original = state.read_bytes()
            raw = bytearray(original)
            raw[-33] ^= 1
            state.write_bytes(raw)
            read_state = ('import nn\ntry:\n    nn.load("model.ckp")\n'
                          'catch err:\n    print(err["code"])\n')
            loaded = invoke(read_state)
            self.assertEqual(loaded.returncode, 0, loaded.stderr)
            self.assertEqual(loaded.stdout.strip(), "checkpoint_format")
            # Preserve the outer checksum while making the packed tensor rank invalid.
            body = original[:-64] + struct.pack("<d", 9.) + original[-56:-32]
            state.write_bytes(body + hashlib.sha256(body).digest())
            loaded = invoke(read_state)
            self.assertEqual(loaded.returncode, 0, loaded.stderr)
            self.assertEqual(loaded.stdout.strip(), "checkpoint_format")

    def test_convolution_padding_geometry_and_budget_error(self):
        self.run_code("""
        import nn
        import tensor as t
        import compute as c
        let x = t.array([1,2,3,4,5,6,7,8,9],"float64",[1,3,3,1])
        let k = t.array([1,1,1,1],"float64",[2,2,1,1])
        c.memory_budget(104)
        try:
            nn.conv2d(x,k)
        catch err:
            print(err["code"])
        c.memory_budget(nil)
        print(t.tolist(nn.conv2d(x,k,nil,2,1)))
        try:
            nn.conv2d(x,k,nil,0)
        catch err:
            print(err["code"])
        try:
            nn.conv2d(x,k,nil,1,2147483647)
        catch err:
            print(err["code"])
        """, "memory_budget\n[[[[1], [5]], [[11], [28]]]]\ndomain\nshape", stress=True)
