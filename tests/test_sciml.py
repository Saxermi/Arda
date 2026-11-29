"""Adapter checkpoint and Scientific ML input contract regressions."""

from pathlib import Path
import subprocess
import unittest

import test_arda

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SciMLTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_adapter_initialization_and_restart(self):
        self.run_code("""
        import nn
        import tensor as t
        let base = t.zeros([3,2],"float64")+0.5
        let x = t.array([1,2,-3,0.7,0.8,1],"float64",[2,3])
        let expected = t.zeros([2,2],"float64")+0.3
        let params = nn.lora_init(3,2,2,17)
        let repeat = nn.lora_init(3,2,2,17)
        let delta = repeat[0]-params[0]
        print(t.sum(delta*delta),t.sum(params[1]))
        let y = nn.lora_linear(x,base,params[0],params[1],2)
        let error = y-nn.linear(x,base)
        print(t.sum(error*error))

        def update(p,state):
            let tracked = nn.parameters(p)
            let loss = nn.mse(nn.lora_linear(x,base,tracked[0],tracked[1],2),expected)
            nn.backward(loss,tracked)
            return nn.adamw(p,nn.gradients(tracked),state,{"lr":0.02})

        let first = update(params,nil)
        nn.save("adapter",first["parameters"],first["state"])
        let loaded = nn.load("adapter")
        let live = update(first["parameters"],first["state"])
        let resumed = update(loaded["parameters"],loaded["state"])
        for i in range(2):
            let diff = live["parameters"][i]-resumed["parameters"][i]
            print(t.sum(diff*diff))
        print(resumed["state"]["step"],t.sum(base))
        """, "0 0\n0\n0\n0\n2 3", stress=True)

    def test_probe_duplicates_and_invalid_input(self):
        self.run_code("""
        import numc as n
        import nn
        import sciml
        import sim
        import tensor as t
        let p = sciml.probe_loss(n.array([1,7,3]),[1,2,1,0],n.array([6,1,4,2]))
        print(p[0],n.tolist(p[1]))
        try:
            sciml.probe_loss(n.array([1]),[-1],n.array([7]))
        catch error:
            print(error["code"])
        try:
            sciml.sine_basis(3,4)
        catch error:
            print(error["code"])
        try:
            nn.lora_init(3,2,3)
        catch error:
            print(error["code"])
        try:
            nn.adafactor(t.zeros([2,2],"float64"),t.zeros([3,2],"float64"),nil,0.01)
        catch error:
            print(error["code"])
        def rate(time,y,p):
            return -p*y
        def invalid(y):
            return [0,n.array([1,2])]
        try:
            sim.terminal_objective(sim.rk4(rate),0,2,1,0.3,0.1,invalid)
        catch error:
            print(error["code"])
        """, "1.875 [-0.25, 1, 0.5]\nindex\nshape\nshape\nshape\nshape", stress=True)

    def test_fourier_convolution_dc_and_domain(self):
        self.run_code("""
        import sciml
        import tensor as t
        let basis = sciml.fourier_basis(1,1)
        let x = t.array([2],"float64",[1,1,1])
        let r = t.array([3],"float64",[1,1,1])
        let z = t.array([-4],"float64",[1,1,1])
        print(t.tolist(sciml.fourier_convolution(x,basis,r,z)))
        try:
            sciml.fourier_basis(8,5)
        catch error:
            print(error["code"])
        try:
            t.put(basis["cosine"],[0,0],7)
        catch error:
            print(error["code"])
        try:
            sciml.fourier_convolution(t.zeros([1,1,2],"float64"),basis,r,z)
        catch error:
            print(error["code"])
        try:
            sciml.fourier_convolution(t.cast(x,"float32"),basis,r,z)
        catch error:
            print(error["code"])
        """, "[[[6]]]\nshape\nreadonly\nshape\ndtype", stress=True)

    def test_training_examples_acceptance(self):
        for name in ("neural_ode", "inverse_heat", "poisson_pinn", "heat_operator", "heat_fno"):
            with self.subTest(example=name):
                result = subprocess.run([test_arda.BIN, EXAMPLES / f"{name}.arda"],
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(result.stdout.split()[0], (name, f"{name}_train"))
