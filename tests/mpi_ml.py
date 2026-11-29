"""Data-parallel AdamW acceptance against a full serial batch."""
import unittest

import mpi_local


class DistributedTrainingTests(unittest.TestCase):
    run_world = mpi_local.MpiTests.run_world

    def test_weighted_training_and_checkpoint_resume_match_serial(self):
        program = """
        import ad
        import distnn as d
        import mpi as m
        import nn
        import tensor as t
        let comm = m.init()
        let rank = m.rank(comm)
        let x = t.array([1,2,-1,0.3,2.5,-1,0.4,0.7,-0.1,-1.2],"float64",[5,2])
        let y = t.array([0.1,-2,1.6,-0.3,2.1],"float64",[5,1])
        let p = [t.permute(t.array([0.4,0.7],"float64",[1,2]),[1,0]),
                 t.array([0.1],"float64")]
        let options = {"lr":0.03,"weight_decay":0.04,"beta1":0.6}
        let model = nil
        if rank == 0:
            model = {"parameters":p,"state":nil}
        let replica = d.start(comm,model,79,options)
        if replica["seed"] != 79:
            raise {"code":"verification","message":"seed was not synchronized"}
        let optimizer = nil
        let squared_error = 0.0
        def compare(a,b):
            let total = 0.0
            for i in range(len(a)):
                let diff = a[i]-b[i]
                total = total+t.sum(diff*diff)
            return total

        for total in [5,3,5]:
            let bounds = d.partition(comm,total)
            def loss(p,lo,hi):
                let features = t.slice(x,0,lo,hi)
                let targets = t.slice(y,0,lo,hi)
                return nn.mse(nn.linear(features,p[0],p[1]),targets)
            def local(active):
                if bounds[0] == bounds[1]:
                    raise {"code":"verification","message":"empty rank evaluated its loss"}
                return loss(active,bounds[0],bounds[1])
            let result = d.step(comm,replica,bounds[1]-bounds[0],local)
            replica = result["replica"]
            let active = nn.parameters(p)
            let objective = loss(active,0,total)
            nn.backward(objective,active)
            let answer = nn.adamw(p,nn.gradients(active),optimizer,options)
            p = answer["parameters"]
            optimizer = answer["state"]
            let state = replica["state"]
            squared_error = squared_error+compare(p,replica["parameters"])
            for name in ["first_moment","second_moment"]:
                squared_error = squared_error+compare(optimizer[name],state[name])
            if result["samples"] != total or abs(result["loss"]-ad.value(objective)) > 1e-12 or optimizer["step"] != state["step"]:
                raise {"code":"verification","message":"global metrics differed"}
            if state["step"] == 2:
                d.save(comm,"checkpoint",replica)
                let path = nil
                if rank == 0:
                    path = "checkpoint"
                let resumed = d.start(comm,path,79)
                for name in ["first_moment","second_moment"]:
                    squared_error = squared_error+compare(resumed["state"][name],state[name])
                squared_error = squared_error+compare(resumed["parameters"],replica["parameters"])
                replica = resumed

        if squared_error > 1e-24:
            raise {"code":"verification","message":"distributed parameters or moments differed"}
        print(rank,replica["state"]["step"],squared_error < 1e-24)
        """
        for ranks in (1, 2, 4):
            with self.subTest(ranks=ranks):
                self.assertEqual(self.run_world(program, ranks=ranks),
                                 [f"{r} 3 nae" for r in range(ranks)])

    def test_coherent_errors_allow_retry(self):
        output = self.run_world("""
        import distnn as d
        import mpi as m
        import tensor as t
        let comm = m.init()
        let r = m.rank(comm)
        try:
            d.start(comm,"missing-checkpoint")
        catch e:
            print(r,e["code"],e["stage"],e["rank"])
        let p = t.zeros([2],"float64")
        let a = d.start(comm,{"parameters":[p],"state":nil})
        def broken(active):
            if r == 1:
                raise {"code":"sample","message":"invalid input"}
            return t.sum(active[0])
        try:
            d.step(comm,a,1,broken)
        catch e:
            print(r,e["code"],e["stage"],e["rank"])
        try:
            d.step(comm,a,0)
        catch e:
            print(r,e["code"])
        def good(active):
            return t.sum(active[0])
        let invalid = d.start(comm,{"parameters":[p],"state":nil},0,{"lr":0})
        try:
            d.step(comm,invalid,1,good)
        catch e:
            print(r,e["code"],e["stage"],e["rank"])
        let update = d.step(comm,a,1,good)
        try:
            d.save(comm,"checkpoint",update["replica"],1)
        catch e:
            print(r,e["code"],e["stage"],e["rank"])
        d.save(comm,"checkpoint",update["replica"])
        print(r,update["replica"]["state"]["step"],t.sum(a["parameters"][0]))
        """, ranks=2)
        lines = []
        for r in range(2):
            lines.extend([f"{r} distnn_rank initialize 0", f"{r} distnn_rank objective 1",
                          f"{r} shape", f"{r} distnn_rank optimizer 0", f"{r} distnn_rank checkpoint 0", f"{r} 1 0"])
        self.assertEqual(output, sorted(lines))
