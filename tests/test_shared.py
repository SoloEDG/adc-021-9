import unittest
import os
import tempfile
from pathlib import Path

import numpy as np

from contrastive.pairs import synthetic
from contrastive.towers import initialize, encode
from contrastive.objective import anchor_loss
from contrastive.state import State
from contrastive.sharing import SharingPlan, ShareGroup, CANONICAL_SLOTS
from contrastive.engine import Trainer, reference, forward_backward
from contrastive.checkpoint import save, load

ROOT = Path(__file__).resolve().parents[1]


def shared_loss(state, data, perturb=None):
    logical = {k: v.copy() for k, v in state.params.items()}
    if perturb is not None:
        name, index, delta = perturb
        logical[name][index] += delta
    view = state.effective_plan().slot_view(logical)
    left = np.asarray([p.left for p in data], dtype=np.float64)
    right = np.asarray([p.right for p in data], dtype=np.float64)
    a, _ = encode(left, view, 'left')
    b, _ = encode(right, view, 'right')
    loss, _, _, _ = anchor_loss(a, b, np.arange(len(data)), state.log_scale)
    return float(loss)


class Declaration(unittest.TestCase):
    def test_independent_plan_is_six_identities(self):
        plan = SharingPlan.independent(4, 3, 8, 5)
        self.assertEqual(plan.logical_names, CANONICAL_SLOTS)
        self.assertEqual({v for v in plan.binding.values()}, set(CANONICAL_SLOTS))
        self.assertEqual(plan.groups, ())

    def test_shared_projection_binds_two_slots_to_one_identity(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        self.assertEqual(plan.binding['left_w2'], 'proj')
        self.assertEqual(plan.binding['right_w2'], 'proj')
        self.assertEqual(plan.binding['left_w1'], 'left_w1')
        self.assertEqual(plan.logical_names,
                         ('left_w1', 'left_b1', 'right_w1', 'right_b1', 'proj'))
        self.assertEqual(plan.logical_shapes['proj'], (8, 5))
        view = plan.slot_view({'proj': np.zeros((8, 5)), **{s: np.zeros(plan.logical_shapes[s])
                                                             for s in ('left_w1', 'left_b1', 'right_w1', 'right_b1')}})
        self.assertIs(view['left_w2'], view['right_w2'])
        self.assertEqual(plan.fingerprint(), SharingPlan.shared_projection(4, 3, 8, 5, 'proj').fingerprint())
        self.assertNotEqual(plan.fingerprint(),
                            SharingPlan.shared_projection(4, 3, 8, 5, 'other').fingerprint())

    def test_conflicting_declarations_rejected(self):
        with self.assertRaises(ValueError):
            SharingPlan(4, 3, 8, 5, groups=[
                ShareGroup('proj', ('left_w2', 'right_w2')),
                ShareGroup('dup', ('right_w2',)),
            ])
        with self.assertRaises(ValueError):
            SharingPlan(4, 3, 8, 5, groups=[
                ShareGroup('proj', ('left_w2', 'right_w2'), shape=(8, 6)),
            ])
        with self.assertRaises(ValueError):
            SharingPlan(4, 3, 8, 5, groups=[ShareGroup('left_w2', ('left_w2', 'right_w2'))])
        with self.assertRaises(ValueError):
            SharingPlan(4, 3, 8, 5, groups=[ShareGroup('proj', ('left_w2',))])
        with self.assertRaises(ValueError):
            SharingPlan(4, 3, 8, 5, owner='rank-0')
        with self.assertRaises(ValueError):
            ShareGroup.from_dict({'id': 'bad-id', 'members': ['left_w2', 'right_w2']})

    def test_declaration_json_input_roundtrip(self):
        plan = SharingPlan.from_file(ROOT / 'examples' / 'shared_projection.json')
        self.assertEqual((plan.left_dim, plan.right_dim, plan.hidden, plan.embedding), (8, 6, 64, 32))
        self.assertEqual([g.identity for g in plan.groups], ['shared_proj'])
        again = SharingPlan.from_dict(plan.to_dict())
        self.assertEqual(again, plan)
        self.assertEqual(again.fingerprint(), plan.fingerprint())


class SharedState(unittest.TestCase):
    def test_fresh_shared_has_single_matrix_and_moments(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        s = State.fresh(4, 3, 8, 5, seed=7, sharing=plan)
        self.assertEqual(set(s.params), set(plan.logical_names))
        for k in s.params:
            self.assertEqual(s.m[k].shape, s.params[k].shape)
            self.assertEqual(s.v[k].shape, s.params[k].shape)
        self.assertIs(plan.slot_view(s.params)['left_w2'], s.params['proj'])

    def test_shared_init_is_deterministic(self):
        plan = SharingPlan.shared_projection(8, 6, 64, 32)
        a = State.fresh(8, 6, 64, 32, seed=128, sharing=plan)
        b = State.fresh(8, 6, 64, 32, seed=128, sharing=plan)
        self.assertEqual(a.fingerprint(), b.fingerprint())
        for k in a.params:
            np.testing.assert_array_equal(a.params[k], b.params[k])
        # The shared projection is initialized exactly once and is not one of
        # two independently drawn slot matrices.
        self.assertNotIn('left_w2', a.params)
        self.assertNotIn('right_w2', a.params)
        self.assertEqual(a.params['shared_proj'].shape, (64, 32))

    def test_from_slot_parameters_requires_equal_values(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        slots = initialize(4, 3, 8, 5, seed=11)
        with self.assertRaises(ValueError):
            State.from_slot_parameters(slots, plan)
        fixed = dict(slots)
        fixed['right_w2'] = slots['left_w2'].copy()
        s = State.from_slot_parameters(fixed, plan)
        self.assertEqual(set(s.params), set(plan.logical_names))
        np.testing.assert_array_equal(s.params['proj'], slots['left_w2'])
        self.assertEqual(s.step, 0)

    def test_adopt_sharing_rules(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5)
        legacy = State.fresh(4, 3, 8, 5, seed=11)
        with self.assertRaises(ValueError):
            legacy.adopt_sharing(plan)  # seed init has unequal w2
        equal = State.fresh(4, 3, 8, 5, seed=11)
        equal.params['right_w2'] = equal.params['left_w2'].copy()
        adopted = equal.adopt_sharing(plan)
        self.assertEqual(set(adopted.params), set(plan.logical_names))
        self.assertIs(adopted.sharing, plan)
        trained, _ = reference(equal, synthetic(4, 4, 3, seed=1))
        with self.assertRaises(ValueError):
            trained.adopt_sharing(plan)  # trained state carries separate moments


class SharedMath(unittest.TestCase):
    def test_shared_gradient_is_combined_and_fd_checked(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        state = State.fresh(4, 3, 8, 5, seed=7, sharing=plan)
        data = synthetic(6, 4, 3, seed=7)
        loss, grad, gs = forward_backward(state, data)
        self.assertTrue(np.isfinite(loss) and np.isfinite(gs))
        rng = np.random.default_rng(0)
        for idx in [(0, 0), (3, 4), (7, 2), (int(rng.integers(0, 8)), int(rng.integers(0, 5)))]:
            lp = shared_loss(state, data, ('proj', idx, 1e-6))
            lm = shared_loss(state, data, ('proj', idx, -1e-6))
            fd = (lp - lm) / 2e-6
            self.assertLess(abs(fd - grad['proj'][idx]), 1e-6)
        # The shared gradient must equal the sum of the two tower pullbacks.
        view = plan.slot_view(state.params)
        a, ca = encode(np.asarray([p.left for p in data]), view, 'left')
        b, cb = encode(np.asarray([p.right for p in data]), view, 'right')
        _, ga, gb, _ = anchor_loss(a, b, np.arange(len(data)), state.log_scale)
        from contrastive.towers import pullback
        gl = pullback(ga, ca, view, 'left')
        gr = pullback(gb, cb, view, 'right')
        np.testing.assert_allclose(grad['proj'], gl['left_w2'] + gr['right_w2'], atol=1e-14)

    def test_distributed_three_steps_match_central_single_variable(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        state = State.fresh(4, 3, 8, 5, seed=7, sharing=plan)
        data = synthetic(12, 4, 3, seed=7)
        counts = [5, 4, 3]
        with Trainer(3, timeout=30.) as tr:
            self.assertEqual(len(set(tr._connections)), 3)
            for step in range(3):
                expected, ref = reference(state, data)
                got, report = tr.step(state, data, counts=counts)
                self.assertEqual(len(set(report['worker_pids'])), 3)
                self.assertNotIn(os.getpid(), report['worker_pids'])
                self.assertEqual(report['optimizer_owner']['pid'], os.getpid())
                self.assertTrue(all(v > 0 for v in report['shared_rank_contributions']['proj']))
                for k in state.params:
                    np.testing.assert_allclose(got.params[k], expected.params[k], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(got.m[k], expected.m[k], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(got.v[k], expected.v[k], atol=1e-11, rtol=0)
                    self.assertLess(
                        float(np.max(np.abs(report['gradients'][k] - ref['gradients'][k]))), 1e-5)
                state = got
        self.assertEqual(state.step, 3)
        self.assertEqual(set(state.params), set(plan.logical_names))


class IndependenceAndRejection(unittest.TestCase):
    def test_equal_values_without_declaration_still_split(self):
        state = State.fresh(4, 3, 8, 5, seed=9)
        state.params['right_w2'] = state.params['left_w2'].copy()
        data = synthetic(10, 4, 3, seed=9)
        with Trainer(2, timeout=30.) as tr:
            got, _ = tr.step(state, data, counts=[6, 4])
        self.assertIsNot(got.params['left_w2'], got.params['right_w2'])
        self.assertGreater(float(np.max(np.abs(got.params['left_w2'] - got.params['right_w2']))), 1e-8)
        self.assertGreater(float(np.max(np.abs(got.m['left_w2'] - got.m['right_w2']))), 0.0)
        self.assertNotIn('proj', got.params)

    def test_conflicting_step_declaration_rejected_and_retry(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5)
        state = State.fresh(4, 3, 8, 5, seed=7, sharing=plan)
        alias = SharingPlan.shared_projection(4, 3, 8, 5, identity='alias')
        data = synthetic(6, 4, 3, seed=7)
        before = state.fingerprint()
        with Trainer(2, timeout=30.) as tr:
            with self.assertRaises(ValueError):
                tr.step(state, data, counts=[3, 3], sharing=alias)
            self.assertEqual(state.fingerprint(), before)
            self.assertEqual(state.step, 0)
            got, report = tr.step(state, data, counts=[3, 3])
            self.assertEqual(got.step, 1)
            self.assertEqual(report['sharing_fingerprint'], plan.fingerprint())

    def test_step_level_adoption_inconsistent_then_corrected(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5)
        bad = State.fresh(4, 3, 8, 5, seed=11)
        data = synthetic(6, 4, 3, seed=11)
        with Trainer(2, timeout=30.) as tr:
            with self.assertRaises(ValueError):
                tr.step(bad, data, counts=[3, 3], sharing=plan)
            self.assertEqual(bad.step, 0)
            good = State.fresh(4, 3, 8, 5, seed=11)
            good.params['right_w2'] = good.params['left_w2'].copy()
            got, _ = tr.step(good, data, counts=[3, 3], sharing=plan)
            self.assertEqual(set(got.params), set(plan.logical_names))
            self.assertEqual(got.step, 1)


class CheckpointTopology(unittest.TestCase):
    def test_shared_checkpoint_recovers_across_worlds(self):
        plan = SharingPlan.shared_projection(4, 3, 8, 5, identity='proj')
        state = State.fresh(4, 3, 8, 5, seed=7, sharing=plan)
        data = synthetic(12, 4, 3, seed=7)
        with Trainer(3, timeout=30.) as tr:
            state, _ = tr.step(state, data, counts=[5, 4, 3])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'shared.json'
            save(path, state)
            raw = json_load(path)
            self.assertEqual(sorted(raw['state']['params']), sorted(plan.logical_names))
            self.assertNotIn('left_w2', raw['state']['params'])
            restored = load(path)
            self.assertEqual(restored.fingerprint(), state.fingerprint())
            with Trainer(2, timeout=30.) as tr:
                expected, _ = reference(restored, data)
                got, _ = tr.step(load(path), data, counts=[7, 5])
                np.testing.assert_allclose(got.params['proj'], expected.params['proj'], atol=1e-11)
                self.assertEqual(len(got.m), 5)
                self.assertIn('proj', got.m)
            with Trainer(4, timeout=30.) as tr:
                expected, _ = reference(load(path), data)
                got, _ = tr.step(load(path), data, counts=[3, 3, 3, 3])
                np.testing.assert_allclose(got.params['proj'], expected.params['proj'], atol=1e-11)
                self.assertEqual(got.m['proj'].shape, (8, 5))

    def test_independent_checkpoint_not_merged(self):
        state = State.fresh(4, 3, 8, 5, seed=9)
        state.params['right_w2'] = state.params['left_w2'].copy()
        data = synthetic(8, 4, 3, seed=9)
        with Trainer(2, timeout=30.) as tr:
            state, _ = tr.step(state, data, counts=[4, 4])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'indep.json'
            save(path, state)
            with Trainer(3, timeout=30.) as tr:
                got, _ = tr.step(load(path), data, counts=[3, 3, 2])
            self.assertEqual(set(got.params), set(CANONICAL_SLOTS))
            self.assertIsNot(got.m['left_w2'], got.m['right_w2'])
            self.assertGreater(float(np.max(np.abs(got.m['left_w2'] - got.m['right_w2']))), 0.0)


class ByteBudget(unittest.TestCase):
    def test_unique_logical_bytes_and_saving(self):
        plan = SharingPlan.shared_projection(8, 6, 64, 32)
        shared = State.fresh(8, 6, 64, 32, seed=128, sharing=plan)
        independent = State.fresh(8, 6, 64, 32, seed=128)

        def bytes_of(s):
            return sum(a.nbytes for t in (s.params, s.m, s.v) for a in t.values())

        unique_reference = 8 * 3 * sum(int(np.prod(sh)) for sh in plan.logical_shapes.values())
        self.assertEqual(bytes_of(shared), unique_reference)
        self.assertLess(bytes_of(shared), bytes_of(independent))
        # Exactly one matrix + two moment tables for the shared projection.
        self.assertEqual(shared.params['shared_proj'].nbytes, 64 * 32 * 8)
        self.assertEqual(shared.m['shared_proj'].nbytes, 64 * 32 * 8)
        self.assertEqual(shared.v['shared_proj'].nbytes, 64 * 32 * 8)


def json_load(path):
    import json
    return json.loads(Path(path).read_text())


if __name__ == '__main__':
    unittest.main()
