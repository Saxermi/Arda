"""Runtime CPU dispatch, packed matrix tails and optional vector math."""
import unittest

import test_arda


class CpuKernelTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_matmul_dispatch_and_unaligned_rectangular_tails(self):
        self.run_code("""
        import tensor as t
        import compute as c
        let flags = c.cpu()
        let initial = flags["matmul_kernel"]
        let left = t.view(t.zeros([33*65+1],"float64")+0.25,[33,65],[65,1],1)
        let right = t.view(t.zeros([65*67+1],"float64")-0.5,[65,67],[67,1],1)
        let automatic = t.matmul(left,right)
        let empty = t.matmul(t.zeros([2,0],"float64"),t.zeros([0,2],"float64"))
        print(t.shape(automatic),t.at(automatic,[32,66]),t.tolist(empty))
        let ok = true
        for name in ["reference","sse2","avx2","avx2-fma","neon"]:
            try:
                c.matmul_kernel(name)
                let diff = t.matmul(left,right)-automatic
                ok = ok and t.sum(diff*diff) == 0
            catch issue:
                ok = ok and issue["code"] == "backend"
        c.matmul_kernel("auto")
        print(ok,c.matmul_kernel()==initial,c.vector_math()==false)
        """, "[33, 67] -8.125 [[0, 0], [0, 0]]\nnae nae nae", stress=True)

    def test_packed_team_is_observed_or_unknown(self):
        self.run_code("""
        import tensor as t
        import compute as c
        print(c.cpu()["last_packed_matmul_backend"],c.cpu()["last_packed_matmul_threads"])
        let a = t.zeros([8,8],"float64")+1
        let result = t.matmul(a,a)
        let info = c.cpu()
        let external = c.matmul_kernel()=="cblas"
        print(t.at(result,[0,0]),
              (info["last_packed_matmul_backend"]=="cblas")==external,
              (info["last_packed_matmul_threads"]==nil)==external,
              (info["last_packed_matmul_requested_threads"]==nil)==external)
        let empty = t.matmul(t.zeros([2,0],"float64"),t.zeros([0,2],"float64"))
        let strided = t.view(a,[8,8],[8,-1],7)
        let fallback = t.matmul(strided,a)
        print(t.at(empty,[0,0]),t.at(fallback,[0,0]),
              c.cpu()["last_packed_matmul_backend"]==info["last_packed_matmul_backend"],
              c.cpu()["last_packed_matmul_threads"]==info["last_packed_matmul_threads"])
        """, "mun mun\n8 nae nae nae\n0 8 nae nae", stress=True)

    def test_named_packed_plan_matches_eager_and_reports_workers(self):
        self.run_code("""
        import compute as c
        import tensor as t
        let a = t.array([1,2,3,4],"float64",[2,2])
        let provider = c.matmul_kernel()=="cblas"
        let kernel = "reference"
        if provider:
            kernel = "cblas"
        c.matmul_kernel(kernel)
        let eager = t.matmul(a,a)
        let plan = c.plan("matmul",a,a,{"kernel":kernel})
        let planned = c.execute(plan,a,a)
        let workers = c.last_run()["threads"]
        print(t.tolist(eager),t.tolist(planned),(workers==nil)==provider)
        if not provider:
            print(workers==1 and c.cpu()["last_packed_matmul_threads"]==1)
        else:
            print(c.cpu()["last_packed_matmul_threads"]==nil)
        try:
            c.plan("matmul",t.permute(a,[1,0]),a,{"kernel":kernel})
        catch issue:
            print(issue["code"])
        """, "[[7, 10], [15, 22]] [[7, 10], [15, 22]] nae\nnae\nshape", stress=True)

    def test_fused_multiply_add_requires_explicit_selection(self):
        self.run_code("""
        import tensor as t
        import compute as c
        let cpu = c.cpu()
        if cpu["auto_matmul"] == "avx2" and cpu["fma"]:
            let e = 1/134217728
            let a = t.zeros([5,2],"float64") + t.array([-1,1+e],"float64")
            let b = t.zeros([2,9],"float64") + t.reshape(t.array([1,1-e],"float64"),[2,1])
            let ordinary = t.matmul(a,b)
            c.matmul_kernel("avx2-fma")
            let fused = t.matmul(a,b)
            print(t.at(ordinary,[0,0]) == 0,t.at(fused,[0,0]) == -e*e,t.at(fused,[4,8]) == -e*e)
        else:
            print(true,true,true)
        """, "nae nae nae", stress=True)

    def test_vector_math_is_opt_in_and_preserves_tracked_path(self):
        self.run_code("""
        import tensor as t
        import compute as c
        import ad
        let x = t.zeros([17],"float64")+0.37
        let reference = t.sin(x)+t.cos(x)+t.exp(x)
        if c.cpu()["vector_math_available"]:
            c.vector_math(true)
            let diff = t.sin(x)+t.cos(x)+t.exp(x)-reference
            let tracked = ad.variable(x)
            let ad_result = ad.value(t.sin(tracked)+t.cos(tracked)+t.exp(tracked))
            print(t.sum(diff*diff) < 1e-27,t.sum(ad_result-reference) == 0,c.vector_math(false)==false)
        else:
            try:
                c.vector_math(true)
            catch issue:
                print(issue["code"]=="backend",c.vector_math()==false,true)
        """, "nae nae nae", stress=True)

    def test_opt_in_threads_preserve_results_and_keep_small_calls_serial(self):
        self.run_code("""
        import tensor as t
        import numc as nc
        import high
        import compute as c
        let initial = c.threads()
        try:
            c.threads(0)
        catch issue:
            print(issue["code"],c.threads()==initial)
        if c.cpu()["native_threads_available"]:
            let a = t.zeros([259,257],"float64") + 0.25
            let b = t.zeros([257,261],"float64") - 0.5
            let expected = t.matmul(a,b)
            let left = nc.ones(262147)
            let right = nc.ones(262147)
            let axpy = high.axpy(left,right,0.25)
            c.threads(2)
            let actual = t.matmul(a,b)
            let team = c.cpu()["last_packed_matmul_threads"]
            let error = actual-expected
            let diff = high.axpy(left,right,0.25)-axpy
            let small = t.matmul(t.zeros([2,2],"float64"),t.zeros([2,2],"float64"))
            print(t.sum(error*error)==0,nc.sum(diff*diff)==0,team>=1 and team<=2,c.cpu()["last_packed_matmul_threads"]==1)
            print(c.threads(1)==initial)
        else:
            try:
                c.threads(2)
            catch issue:
                print(issue["code"]=="backend",c.threads()==initial,true,true)
            print(c.threads(1)==initial)
        """, "domain nae\nnae nae nae nae\nnae", stress=True)
