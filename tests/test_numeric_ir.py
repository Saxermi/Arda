"""Typed graph verification, strict schedules and the lifetime of compiled regions."""

import unittest

import test_arda


class NumericIrTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_fusion_preserves_operation_order(self):
        self.run_code("""
        import tensor as t
        import ir as i
        def left(a,b,c):
            return a*b+c
        def right(a,b,c):
            return c+a*b
        let e = 0.000000007450580596923828125
        let a = t.array([1+e,-0.0,2.0],"float64")
        let b = t.array([1-e,1.0,3.0],"float64")
        let c = t.array([-1.0,-0.0,4.0],"float64")
        for f in [left,right]:
            let p = i.compile(f,[a,b,c],{"workspace_bytes":0})
            let info = i.inspect(p)
            let actual = i.execute(p)
            let eager = f(a,b,c)
            print(info["dtype"],info["shape"],info["plan"]["kernel"],
                  info["plan"]["workspace_bytes"],t.tolist(actual))
            print(t.at(actual,[0]) == 0,t.at(actual,[2]) == t.at(eager,[2]),
                  1.0/t.at(actual,[1]) < 0)
        """, "float64 [3] fused 0 [0, -0, 10]\nnae nae nae\n"
             "float64 [3] fused 0 [0, -0, 10]\nnae nae nae", stress=True)

    def test_interruptible_plan_reports_serial_execution_policy(self):
        code = """
        import ir
        import tensor as t
        def kernel(a,b):
            return a*b+a
        let a = t.zeros([65539],"float64")+2
        let p = ir.compile(kernel,[a,a],{"threads":2,"workspace_bytes":262144})
        let run = ir.run(p)
        let trace = ir.run(p,2)
        print(ir.inspect(p)["thread_policy"],ir.inspect(p)["requested_threads"])
        print(run["thread_policy"],run["requested_threads"],run["threads"],t.sum(run["value"]))
        print(trace["thread_policy"],trace["threads"])
        """
        self.run_code(code, "serial_interruptible 2\nserial_interruptible 2 1 393234\nserial_trace 1",
                      flags=("--interruptible",), stress=True)

    def test_folding_elimination_and_workspace(self):
        self.run_code("""
        import tensor as t
        import ir as i
        def f(a,b):
            let unused = a-b
            let factor = 2.0*3.0
            return (a*b+a*b)+factor
        let a = t.array([1,2,3,4,5],"float64")
        let b = t.array([2,3,4,5,6],"float64")
        for enabled in [true,false]:
            let p = i.compile(f,[a,b],{"optimize":enabled,"workspace_bytes":32,
                                       "plan":{"block_elements":5}})
            let e = i.inspect(p)
            print(e["source_operations"],e["live_operations"],e["folded_operations"],
                  e["common_subexpressions"],e["dead_operations"])
            print(e["plan"]["kernel"],e["plan"]["workspace_bytes"] <= 32,t.tolist(i.execute(p)))
        try:
            i.compile(f,[a,b],{"workspace_bytes":0})
        catch e:
            print(e["code"])
        def integer_exact(a):
            return a+((9007199254740993-9007199254740992)*3)
        print(t.tolist(i.execute(i.compile(integer_exact,[a],{"optimize":false}))))
        """, "6 3 1 1 1\ntiled nae [10, 18, 30, 46, 66]\n"
             "6 5 0 0 1\ntiled nae [10, 18, 30, 46, 66]\n"
             "memory_budget\n[4, 5, 6, 7, 8]", stress=True)

    def test_guards_and_collecting_plans(self):
        self.run_code("""
        import tensor as t
        import ir as i
        import compute as c
        def f(a,b):
            return a-b
        def build():
            let a = t.array([1,2,3],"float64")
            let b = t.view(a,[3],[-1],2)
            let inputs = [a,b]
            let p = i.compile(f,inputs)
            inputs[0] = nil
            return [p,a]
        let baseline = c.memory_stats()["tensor_heap_bytes"]
        let saved = build()
        collect()
        collect()
        print(i.inspect(saved[0])["shared_buffer_pairs"],t.tolist(i.execute(saved[0])))
        t.put(saved[1],[0],4.0)
        try:
            i.execute(saved[0])
        catch e:
            print(e["code"])
        saved = nil
        collect()
        collect()
        print(c.memory_stats()["tensor_heap_bytes"] == baseline,
              c.memory_stats()["workspace_reserved_bytes"])
        """, "1 [-2, 0, 2]\nmutation\nnae 0", stress=True)

    def test_rejects_effects_shapes_and_unsupported_types(self):
        self.run_code("""
        import tensor as t
        import ir as i
        def effect(a,b):
            let unused = write_text("forbidden","unexpected effect")
            return a+b
        def different(a,b):
            let invalid = a-b
            return a*2.0
        def shadows(a,b):
            let t = a
            return t.matmul(a,b)
        def overflow(a,b):
            let unused = 9223372036854775807+1
            return a+b
        let a = t.zeros([2],"float64")
        let b = t.zeros([3],"float64")
        let c = t.zeros([2],"float32")
        for f in [effect,different,shadows]:
            try:
                i.compile(f,[a,b])
            catch e:
                print(e["code"])
        try:
            i.compile(different,[a,c])
        catch e:
            print(e["code"])
        try:
            i.compile(overflow,[a,a])
        catch e:
            print(e["message"])
        """, "ir_unsupported\nshape\nir_unsupported\ndtype\ninteger overflow", stress=True)

    def test_matrix_layout_caps_and_binding(self):
        self.run_code("""
        import tensor as t
        import ir as i
        def f(a,b):
            let left = a
            return t.matmul(left,b)
        let a = t.array([1,2,3,4,5,6],"float64",[2,3])
        let b = t.permute(t.array([1,0,2,3,-1,-2],"float64",[2,3]),[1,0])
        for cap in [0,8,512]:
            let p = i.compile(f,[a,b],{"workspace_bytes":cap,"block":4})
            let e = i.inspect(p)
            print(e["shape"],e["plan"]["block"],e["plan"]["workspace_bytes"],
                  t.tolist(i.execute(p)))
        let q = i.compile(f,[t.zeros([3,0],"float64"),t.zeros([0,2],"float64")])
        print(t.tolist(i.execute(q)))
        let p = i.compile(f,[a,b])
        t = nil
        try:
            i.execute(p)
        catch e:
            print(e["code"])
        """, "[2, 2] 4 0 [[7, -5], [16, -5]]\n[2, 2] 1 8 [[7, -5], [16, -5]]\n"
             "[2, 2] 4 48 [[7, -5], [16, -5]]\n[[0, 0], [0, 0], [0, 0]]\nir_binding",
             stress=True)
