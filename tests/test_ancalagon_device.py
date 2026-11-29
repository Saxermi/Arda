"""Device ownership, explicit transfers and asynchronous backend contracts."""

import os
import unittest

import test_arda


class AncalagonDeviceTests(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_cpu_buffer_events_aliases_budgets_and_empty_matmul(self):
        self.run_code("""
        import device as d
        import tensor as t
        let backend = "cpu"
        print(d.available(backend),d.info(backend)["float64"],d.info(backend)["asynchronous"])
        def example():
            let x = d.alloc(backend,[3],"float64")
            let y = d.alloc(backend,[3],"float64")
            let z = d.alloc(backend,[3],"float64")
            try:
                d.download(x)
            catch err:
                print(err["code"])
            let raw = t.array([1,2,3],"float64")
            let event = d.upload(x,t.view(raw,[3],[-1],2))
            t.put(raw,[0],99)
            d.upload(y,t.array([4,5,6],"float64"))
            print(d.poll(event)["complete"],d.poll(event)["transfer_bytes"])
            d.enqueue("axpy",z,x,y,2.0)
            print(t.tolist(d.wait(d.download(z))))
            try:
                d.enqueue("add",x,x,y)
            catch err:
                print(err["code"])
            let out = d.alloc(backend,[2,2],"float64")
            let a = d.alloc(backend,[2,0],"float64")
            let b = d.alloc(backend,[0,2],"float64")
            d.upload(out,t.array([1,2,3,4],"float64",[2,2]))
            d.enqueue("matmul",out,a,b)
            print(t.tolist(d.wait(d.download(out))))
            try:
                d.budget(backend,0)
            catch err:
                print(err["code"])
        example()
        collect()
        collect()
        print(d.info(backend)["allocated_bytes"])
        d.budget(backend,8)
        try:
            d.alloc(backend,[3],"float64")
        catch err:
            print(err["code"])
        """, "nae nae law\ndevice_state\nnae 24\n[10, 9, 8]\ndevice_argument\n"
             "[[0, 0], [0, 0]]\nmemory_budget\n0\nmemory_budget",
             stress=True)

    def test_provider_capabilities_and_cpu_pipeline(self):
        self.run_code("""
        import device as d
        import tensor as t
        let cap = d.info("opencl")
        print(cap["available"] == d.available("opencl"))
        if not cap["available"]:
            try:
                d.alloc("opencl",[1],"float32")
            catch err:
                print(err["code"] == "device_unavailable")
        else:
            print(true)
        let x = t.array([1,2,3,4,5],"float32")
        let r = d.hybrid_axpy(x,x,2,"cpu",0,3)
        print(t.tolist(r["value"]),r["cpu_elements"],r["device_elements"],r["upload_bytes"])
        try:
            d.alloc("cpu",[4],"int32")
        catch err:
            print(err["code"])
        """, "nae\nnae\n[3, 6, 9, 12, 15] 5 0 0\ndtype", stress=True)

    def test_metadata_is_available_without_executing_backends(self):
        self.run_code("""
        import device
        import dist
        import mathdoc
        print(mathdoc.getDescriptor(device.hybrid_axpy)["source"],
              mathdoc.getDescriptor(dist.spmv)["source"])
        print(mathdoc.getTex(dist.pcg,0),type(mathdoc.getMathML(dist.poisson)))
        """, "registry registry\nAx=b string", stress=True)

    def test_missing_gpu_reports_error_and_cpu_remains_available(self):
        actual = self.run_code("""
        import device as d
        if d.available("opencl"):
            print("gpu present")
        else:
            try:
                d.alloc("opencl",[1],"float32")
            catch err:
                print(err["code"])
            print(d.available("cpu"))
        """, stress=True)
        self.assertIn(actual, ("gpu present\n", "device_unavailable\nnae\n"))

    def test_opencl_transfers_kernels_double_buffering_and_pending_gc(self):
        available = self.run_code('import device as d\nprint(d.available("opencl_cpu"))')
        if available.strip() != "nae":
            if os.environ.get("ARDA_REQUIRE_OPENCL_CPU") == "1":
                self.fail("an OpenCL CPU provider is required for this configuration")
            self.skipTest("OpenCL CPU provider unavailable")
        result = self.run_code("""
        import device as d
        import sparse as s
        import tensor as t
        let target = "opencl_cpu"
        def run(dtype,width):
            let src = t.array([1,2,3,4,5,6,7],dtype)
            let x = d.alloc(target,[7],dtype)
            let y = d.alloc(target,[7],dtype)
            let out = d.alloc(target,[7],dtype)
            let upload = d.upload(x,src)
            t.put(src,[0],99)
            d.upload(y,t.array([1,2,3,4,5,6,7],dtype))
            collect()
            print(d.poll(upload)["transfer_bytes"] == 7*width,d.poll(upload)["staging_bytes"] == 7*width)
            d.enqueue("add",out,x,y)
            let result = d.download(out)
            collect()
            collect()
            print(t.tolist(d.wait(result)))
            let reduction = d.alloc(target,[1],dtype)
            d.enqueue("sum",reduction,out)
            print(t.tolist(d.wait(d.download(reduction))))
            let matrix = d.csr(target,s.tridiag(7,-1,2,-1),dtype)
            d.enqueue("spmv",out,x,matrix)
            print(t.tolist(d.wait(d.download(out))))
            let a = d.alloc(target,[2,3],dtype)
            let b = d.alloc(target,[3,2],dtype)
            let c = d.alloc(target,[2,2],dtype)
            d.upload(a,t.array([1,2,3,4,5,6],dtype,[2,3]))
            d.upload(b,t.array([1,0,0,1,1,1],dtype,[3,2]))
            d.enqueue("matmul",c,a,b)
            print(t.tolist(d.wait(d.download(c))))
            let packed = t.array([1,2,3,4,5,6,7],dtype)
            let pipeline = d.hybrid_axpy(packed,packed,2,target,5,2)
            print(t.tolist(pipeline["value"]),pipeline["slots"],pipeline["tiles"],
                  pipeline["upload_bytes"] == 10*width,pipeline["download_bytes"] == 5*width,
                  pipeline["device_workspace_bytes"] == 12*width)
            # Drop handles while transfer staging still belongs to the queue.
            d.upload(x,packed)
        run("float32",4)
        if d.info(target)["float64"]:
            run("float64",8)
        else:
            print("no-fp64")
        collect()
        d.synchronize(target)
        collect()
        collect()
        print(d.info(target)["allocated_bytes"])
        """, stress=True)
        fixture = ("nae nae\n[2, 4, 6, 8, 10, 12, 14]\n[56]\n[0, 0, 0, 0, 0, 0, 8]\n"
                   "[[4, 5], [10, 11]]\n[3, 6, 9, 12, 15, 18, 21] 2 3 nae nae nae\n")
        self.assertIn(result, (fixture * 2 + "0\n", fixture + "no-fp64\n0\n"))
