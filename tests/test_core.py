"""Meaningful invariants: map feasibility, sensor boundary, and feedback chain."""
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from robot_rsi import (BASE,Harness,Policy,World,distances,episode,logit_cache,
                       observation,optimize,plan_local,propose,key,worlds)

class CoreTests(unittest.TestCase):
    def test_maps_are_reproducible_and_solvable(self):
        a,b=worlds(8,5),worlds(8,5)
        for x,y in zip(a,b):
            self.assertTrue(np.array_equal(x.grid,y.grid))
            self.assertEqual(x.optimal,distances(x.grid,x.goal)[x.start])

    def test_safety_mask_prevents_collision(self):
        grid=np.zeros((12,12),dtype=np.uint8)
        w=World(grid,(0,0),(11,11),22)
        logits=np.zeros((12,12,4));logits[:,:,0]=100
        plain=episode(w,logits,BASE)
        guarded=episode(w,logits,Harness(safety=True))
        self.assertGreater(plain['collisions'],0)
        self.assertEqual(guarded['collisions'],0)

    def test_feedback_changes_proposal(self):
        seen={key(BASE)}
        collision,_=propose(BASE,{'collisions':10,'revisits':0},seen,random.Random(0))
        looping,_=propose(BASE,{'collisions':0,'revisits':10},seen,random.Random(0))
        self.assertTrue(collision.safety)
        self.assertGreater(looping.visit_penalty,0)
        self.assertNotEqual(collision,looping)

    def test_planner_does_not_read_outside_radius(self):
        grid=np.zeros((12,12),dtype=np.uint8)
        altered=grid.copy();altered[0,:]=1;altered[11,:]=1
        visits=np.zeros((12,12),dtype=int)
        self.assertEqual(plan_local(grid,(5,5),(10,10),visits,2),
                         plan_local(altered,(5,5),(10,10),visits,2))

    def test_rejected_candidate_keeps_incumbent(self):
        torch.manual_seed(1)
        maps=worlds(9,5)
        cache=logit_cache(Policy(),maps)
        _,history=optimize(maps,cache,5,2)
        for before,after in zip(history,history[1:]):
            if not after['accepted']:
                self.assertEqual(before['config'],after['config'])
            self.assertEqual(before['config'],after['parent_config'])

if __name__=='__main__': unittest.main()
