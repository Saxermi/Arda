"""Static ML formulas and bounded observed run reports."""
import tempfile
import unittest
from pathlib import Path

import test_arda
import test_llm


class MLReportTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_static_formulas_and_export(self):
        self.run_code("""
        import ad
        import distnn
        import mathdoc
        import nn
        for f in [nn.linear,nn.conv2d,nn.layer_norm,nn.attention,nn.mse,nn.cross_entropy,ad.vjp,distnn.step]:
            print(type(f.getTex()),type(mathdoc.getMathML(f)))
        print(type(ad.vjp.getTex(3)),type(nn.attention.getTex(2)),mathdoc.getDescriptor(distnn.step)["backend"])
        print(mathdoc.export(nn.attention,"attention.mathml","mathml")>20)
        """, "string string\n" * 8 + "string string mpi\nnae", stress=True)

    def test_training_report_persists_metadata_and_checks_inputs(self):
        self.run_code("""
        import experiment
        import mlreport as m
        import tensor as t
        let p = [t.zeros([2,3],"float64"),t.zeros([3],"float64")]
        let losses = [0.6,0.14]
        let tolerance = {"check":1e-5}
        let report = m.training(p,losses,18,0.75,tolerance,2,71)
        experiment.save("run",report)
        push(losses,4)
        tolerance["check"] = 6
        let old = experiment.load("run")
        print(old["kind"],old["parameters"],old["parameter_bytes"],old["samples_per_second"],
              old["ranks"],old["seed"],old["loss_curve"],old["tolerances"]["check"])
        print(len(report["loss_curve"]),report["tolerances"]["check"])
        try:
            m.training(p,[0.2],4,0.0)
        catch e:
            print(e["code"])
        try:
            m.training(p,[0.2],4,2,{"error":-0.01})
        catch e:
            print(e["code"])
        try:
            m.training(p,[t.zeros([1],"float64")],4,2)
        catch e:
            print(e["code"])
        """, "training 9 72 24 2 71 [0.6, 0.14] 1e-05\n2 1e-05\ndomain\ndomain\nnonfinite",
                      stress=True)

    def test_llama_report_counts_tied_parameters_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            tensors = test_llm.fixture(path / "model.gguf", quant=True)
            count = sum(len(values) for _, values in tensors.values())
            result = test_llm.run(path, """
                import llm
                import mlreport as m
                let s = llm.open("model.gguf",{"context":8})
                llm.prefill(s,[1,4])
                llm.step(s,3)
                let report = m.inference(s,2,0.25,1,0.5,0.3,{"logit_atol":1e-7})
                print(report["kind"],report["parameters"],report["context"],report["ttft_seconds"],
                      report["prefill"]["tokens_per_second"],report["decode"]["tokens_per_second"],
                      report["session"]["position"])
                print(m.inference(s,0,0,0,0)["decode"]["tokens_per_second"])
                llm.close(s)
                """)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), f"inference {count} 8 0.3 8 2 3\nmun")
