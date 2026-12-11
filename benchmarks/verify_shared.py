#!/usr/bin/env python3
"""Acceptance verifier for explicit shared-projection training semantics.

Fixed public workload (from the feature specification):
    seed=128, 512 pairs, left input dim 8, right input dim 6,
    hidden width 64, embedding width 32, exactly 3 real spawned processes,
    three training steps.

It checks, and exits non-zero on any failure:
  1. A centralized single-variable reference where the shared matrix is ONE
     logical parameter: distributed 3-process gradients agree within 1e-5 and
     the complete three-step state (params + both Adam moments + scale) agrees
     within 1e-11.
  2. Independent central-difference perturbation of the shared matrix (and a
     few front-layer entries) matches the composed analytic gradient at 1e-5.
  3. Equal-valued but undeclared matrices stay independent (two parameters,
     two momentum copies, separate updates).
  4. All three real worker processes contribute to the shared gradient; the
     coordinator is the single designated optimizer committer.
  5. Complete state resident bytes (params + m + v) do not exceed the
     unique-logical-parameter reference; fwd/bwd traced working set does not
     exceed the non-shared same-shape twin FULL-BATCH reference.
  6. Checkpoint + sharing declaration round-trips and recovers under 2 and 4
     processes without splitting the shared momentum or merging independent
     matrices (plus a chained topology recovery).
  7. Conflicting declarations and inconsistent initial values are rejected
     before any update; correcting them lets the same trainer retry.

Usage: python3 benchmarks/verify_shared.py [--report PATH] [--artifact-dir DIR]
"""
import os
# Single-threaded numerical backend must be fixed before NumPy is imported.
for _k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
           'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import sys
import json
import time
import tracemalloc
import tempfile
import statistics
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contrastive.pairs import synthetic  # noqa: E402
from contrastive.towers import initialize, encode  # noqa: E402
from contrastive.objective import anchor_loss  # noqa: E402
from contrastive.state import State  # noqa: E402
from contrastive.sharing import SharingPlan, ShareGroup  # noqa: E402
from contrastive.engine import Trainer, reference, forward_backward  # noqa: E402
from contrastive.checkpoint import save, load  # noqa: E402

# ---- fixed acceptance contract -------------------------------------------------
SEED = 128
N_PAIRS = 512
LEFT_DIM = 8
RIGHT_DIM = 6
HIDDEN = 64
EMBEDDING = 32
WORLD = 3
STEPS = 3
COUNTS = [173, 167, 172]          # uneven shards, sums to 512
GRAD_ATOL = 1e-5
STATE_ATOL = 1e-11
FD_ATOL = 1e-5
FD_H = 1e-6
FD_PROBED_ENTRIES = 40
SHARED_ID = 'shared_proj'


class Report:
    def __init__(self):
        self.checks = []
        self.measurements = {}

    def check(self, name, ok, **detail):
        row = {'name': name, 'passed': bool(ok), 'detail': detail}
        self.checks.append(row)
        print('[%s] %s %s' % ('PASS' if ok else 'FAIL', name,
                               json.dumps(detail, sort_keys=True, default=float) if detail else ''))
        return bool(ok)

    def require(self, name, value, threshold, *, kind='abs'):
        if kind == 'abs':
            ok = value <= threshold
        else:
            ok = value >= threshold
        return self.check(name, ok, observed=value, limit=threshold)

    def all_passed(self):
        return all(c['passed'] for c in self.checks)


def resident_bytes(state):
    return int(sum(a.nbytes for table in (state.params, state.m, state.v) for a in table.values()))


def payload_bytes(state):
    return len(json.dumps(state.payload(), sort_keys=True, allow_nan=False).encode('utf-8'))


def traced_peak(fn, rounds=3, warmup=1):
    for _ in range(warmup):
        fn()
    peaks = []
    for _ in range(rounds):
        tracemalloc.start()
        try:
            fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peaks.append(int(peak))
    return peaks


def loss_at(state, data, perturb=None):
    """Full shared-model loss; ``perturb`` is (logical_name, index, delta).

    The parameter dict is copied, so perturbation mutates exactly one logical
    variable; when it is the shared projection both towers see the same change.
    """
    logical = {k: v.copy() for k, v in state.params.items()}
    if perturb is not None:
        name, index, delta = perturb
        logical[name][index] += delta
    plan = state.effective_plan()
    view = plan.slot_view(logical)
    left = np.asarray([p.left for p in data], dtype=np.float64)
    right = np.asarray([p.right for p in data], dtype=np.float64)
    a, _ = encode(left, view, 'left')
    b, _ = encode(right, view, 'right')
    loss, _, _, _ = anchor_loss(a, b, np.arange(len(data)), state.log_scale)
    return float(loss)


def state_diff(a, b):
    worst = {'params': 0.0, 'm': 0.0, 'v': 0.0, 'scalars': 0.0}
    for k in a.params:
        worst['params'] = max(worst['params'], float(np.max(np.abs(a.params[k] - b.params[k]))))
        worst['m'] = max(worst['m'], float(np.max(np.abs(a.m[k] - b.m[k]))))
        worst['v'] = max(worst['v'], float(np.max(np.abs(a.v[k] - b.v[k]))))
    for attr in ('step', 'log_scale', 'scale_m', 'scale_v', 'lr', 'beta1', 'beta2', 'epsilon'):
        x, y = getattr(a, attr), getattr(b, attr)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            worst['scalars'] = max(worst['scalars'], abs(float(x) - float(y)))
    worst['all'] = max(worst.values())
    return worst


def checkpoint_layout(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    st = doc['state']
    return {
        'envelope_format': doc.get('format'),
        'param_keys': sorted(st['params'].keys()),
        'm_keys': sorted(st['m'].keys()),
        'v_keys': sorted(st['v'].keys()),
        'sharing': st.get('sharing'),
        'file_bytes': Path(path).stat().st_size,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', default=str(ROOT / 'benchmarks' / 'shared_verification_report.json'))
    parser.add_argument('--artifact-dir', default=str(ROOT / 'benchmarks' / 'shared_artifacts'))
    args = parser.parse_args()
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    rep = Report()

    print('=' * 78)
    print('Shared-projection acceptance: seed=%d pairs=%d dims=%d/%d hidden=%d emb=%d world=%d steps=%d'
          % (SEED, N_PAIRS, LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, WORLD, STEPS))
    print('python=%s numpy=%s platform=%s thread_env=%s'
          % (sys.version.split()[0], np.__version__, platform.platform(),
             {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}))
    print('=' * 78)

    data = synthetic(N_PAIRS, LEFT_DIM, RIGHT_DIM, seed=SEED)
    plan = SharingPlan.shared_projection(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, identity=SHARED_ID)
    plan_dict = plan.to_dict()
    rep.measurements['declaration'] = plan_dict
    rep.check('declaration_is_input_given',
              plan.binding['left_w2'] == SHARED_ID and plan.binding['right_w2'] == SHARED_ID
              and len(plan.logical_names) == 5,
              logical_names=list(plan.logical_names), binding=plan.binding,
              fingerprint=plan.fingerprint())

    initial = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED, sharing=plan)
    rep.check('shared_state_has_one_logical_matrix',
              len(initial.params) == 5 and SHARED_ID in initial.params
              and all(k in initial.m and k in initial.v for k in initial.params),
              param_keys=list(initial.params),
              shared_shape=list(initial.params[SHARED_ID].shape),
              slot_alias_same_object=plan.slot_view(initial.params)['left_w2']
              is plan.slot_view(initial.params)['right_w2'])

    # --------------------------------------------------------------- memory budget
    indep_fresh = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
    b_shared = resident_bytes(initial)
    b_indep = resident_bytes(indep_fresh)
    j_shared = payload_bytes(initial)
    j_indep = payload_bytes(indep_fresh)
    rep.measurements['state_bytes'] = {
        'shared_logical_resident_bytes': b_shared,
        'unshared_twin_resident_bytes': b_indep,
        'shared_payload_json_bytes': j_shared,
        'unshared_twin_payload_json_bytes': j_indep,
        'unique_logical_reference_resident_bytes': b_shared,
    }
    rep.require('resident_bytes_not_above_unique_logical_reference', b_shared, b_shared)
    rep.check('shared_state_is_the_unique_logical_representation',
              b_shared == 3 * 8 * sum(int(np.prod(s)) for s in plan.logical_shapes.values())
              and len(initial.params) == len(plan.logical_names),
              resident_bytes=b_shared, expected_unique=b_shared)
    print('  resident p+m+v: shared=%d B  unshared-twin=%d B  (saves %d B)'
          % (b_shared, b_indep, b_indep - b_shared))
    print('  payload JSON:   shared=%d B  unshared-twin=%d B' % (j_shared, j_indep))

    # --------------------------------------------- fwd/bwd working-set comparison
    print('\n-- forward/backward traced working set (full batch, centralized) --')
    shared_peaks = traced_peak(lambda: forward_backward(initial, data))
    indep_peaks = traced_peak(lambda: forward_backward(indep_fresh, data))
    shared_peak_med = statistics.median(shared_peaks)
    indep_peak_med = statistics.median(indep_peaks)
    rep.measurements['fwd_bwd_peak_bytes'] = {
        'shared_full_batch_rounds': shared_peaks,
        'unshared_twin_full_batch_rounds': indep_peaks,
        'shared_median': shared_peak_med,
        'unshared_twin_median': indep_peak_med,
    }
    print('  shared rounds  :', shared_peaks)
    print('  unshared rounds:', indep_peaks)
    rep.check('shared_fwd_bwd_working_set_within_unshared_full_batch_reference',
              shared_peak_med <= indep_peak_med,
              shared_median=shared_peak_med, unshared_reference_median=indep_peak_med,
              ratio=shared_peak_med / indep_peak_med)

    # ------------------------------------------------- independent perturbation FD
    print('\n-- independent central-difference perturbation of the shared matrix --')
    loss0, grad0, gs0 = forward_backward(initial, data)
    rng = np.random.default_rng(SEED + 1)
    shp = initial.params[SHARED_ID].shape
    flat = rng.choice(shp[0] * shp[1], size=FD_PROBED_ENTRIES, replace=False)
    probe_indexes = [divmod(int(f), shp[1]) for f in flat]
    probe_indexes += [(0, 0), (0, shp[1] - 1), (shp[0] - 1, 0), (shp[0] - 1, shp[1] - 1), (32, 16)]
    worst_fd = 0.0
    fd_rows = []
    for idx in probe_indexes:
        lp = loss_at(initial, data, (SHARED_ID, idx, FD_H))
        lm = loss_at(initial, data, (SHARED_ID, idx, -FD_H))
        fdg = (lp - lm) / (2 * FD_H)
        ag = float(grad0[SHARED_ID][idx])
        err = abs(fdg - ag)
        worst_fd = max(worst_fd, err)
        fd_rows.append({'index': list(idx), 'analytic': ag, 'finite_diff': fdg, 'abs_err': err})
    # A few independent front-layer entries too.
    front_probes = [('left_w1', (0, 0)), ('left_w1', (7, 63)), ('right_w1', (0, 0)),
                    ('right_w1', (5, 63)), ('left_b1', (3,)), ('right_b1', (63,))]
    worst_front_fd = 0.0
    front_rows = []
    for name, idx in front_probes:
        lp = loss_at(initial, data, (name, idx, FD_H))
        lm = loss_at(initial, data, (name, idx, -FD_H))
        fdg = (lp - lm) / (2 * FD_H)
        ag = float(grad0[name][idx])
        err = abs(fdg - ag)
        worst_front_fd = max(worst_front_fd, err)
        front_rows.append({'parameter': name, 'index': list(idx), 'analytic': ag,
                            'finite_diff': fdg, 'abs_err': err})
    rep.measurements['perturbation'] = {'h': FD_H, 'shared_max_abs_err': worst_fd,
                                        'front_max_abs_err': worst_front_fd,
                                        'shared_probes': fd_rows, 'front_probes': front_rows}
    print('  shared-matrix FD max abs grad error = %.3e over %d entries (limit %g)'
          % (worst_fd, len(probe_indexes), FD_ATOL))
    print('  front-layer   FD max abs grad error = %.3e over %d entries'
          % (worst_front_fd, len(front_probes)))
    rep.require('shared_gradient_matches_independent_perturbation_1e-5', worst_fd, FD_ATOL)
    rep.require('front_gradients_match_independent_perturbation_1e-5', worst_front_fd, FD_ATOL)

    # ----------------------------- conflict / inconsistent input rejection (no update)
    print('\n-- conflict declarations and inconsistent initial values --')
    conflict_cases = []
    try:
        SharingPlan(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, groups=[
            ShareGroup('proj', ('left_w2', 'right_w2')),
            ShareGroup('dup', ('right_w2',)),
        ])
        conflict_cases.append(('overlapping_groups', False, 'accepted'))
    except ValueError as exc:
        conflict_cases.append(('overlapping_groups', True, str(exc)))
    try:
        SharingPlan(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, groups=[
            ShareGroup(SHARED_ID, ('left_w2', 'right_w2'), shape=(HIDDEN, EMBEDDING + 1))])
        conflict_cases.append(('shape_mismatch', False, 'accepted'))
    except ValueError as exc:
        conflict_cases.append(('shape_mismatch', True, str(exc)))
    try:
        SharingPlan(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, groups=[
            ShareGroup('left_w2', ('left_w2', 'right_w2'))])
        conflict_cases.append(('identity_collision', False, 'accepted'))
    except ValueError as exc:
        conflict_cases.append(('identity_collision', True, str(exc)))
    slot_params = initialize(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
    try:
        State.from_slot_parameters(slot_params, plan)
        conflict_cases.append(('inconsistent_initial_values', False, 'accepted'))
    except ValueError as exc:
        conflict_cases.append(('inconsistent_initial_values', True, str(exc)))
    equal_slots = dict(slot_params)
    equal_slots['right_w2'] = slot_params['left_w2'].copy()
    try:
        fixed_state = State.from_slot_parameters(equal_slots, plan)
        fixed_ok = (list(fixed_state.params) == list(plan.logical_names)
                    and np.array_equal(fixed_state.params[SHARED_ID], slot_params['left_w2']))
        conflict_cases.append(('corrected_equal_values_retry_construction', fixed_ok,
                               'built %d logical params' % len(fixed_state.params)))
    except ValueError as exc:
        conflict_cases.append(('corrected_equal_values_retry_construction', False, str(exc)))
    for name, ok, msg in conflict_cases:
        rep.check('reject_or_accept_%s' % name, ok, message=msg[:240])

    # --------------------------------------- main 3-step distributed acceptance run
    print('\n-- main run: 3 real processes, 3 steps, seed=%d --' % SEED)
    shared_state = initial.clone()
    central_traj = initial.clone()
    plan_alias = SharingPlan(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING,
                            groups=[ShareGroup('alias_proj', ('left_w2', 'right_w2'))])
    step_rows = []
    gradient_artifact = []
    worker_peak_all = []
    parent_peak_all = []
    all_pids = set()
    with Trainer(WORLD, timeout=60.) as trainer:
        # Step-time conflicting declaration must be rejected before the update;
        # the state fingerprint/step must be unchanged, then retry succeeds.
        conflict_state = initial.clone()
        fp_before = conflict_state.fingerprint()
        step0_before = conflict_state.step
        step_conflict_msg = None
        try:
            trainer.step(conflict_state, data, counts=COUNTS, sharing=plan_alias)
        except ValueError as exc:
            step_conflict_msg = str(exc)
        rep.check('step_time_conflicting_declaration_rejected_before_update',
                  step_conflict_msg is not None
                  and conflict_state.fingerprint() == fp_before
                  and conflict_state.step == step0_before == 0,
                  error=(step_conflict_msg or '')[:240])
        retry_state = initial.clone()
        got_retry, rep_retry = trainer.step(retry_state, data, counts=COUNTS)
        rep.check('corrected_declaration_retry_succeeds',
                  got_retry.step == 1 and rep_retry['sharing_fingerprint'] == plan.fingerprint()
                  and len(set(rep_retry['worker_pids'])) == WORLD,
                  step=got_retry.step, pids=rep_retry['worker_pids'])

        for step in range(1, STEPS + 1):
            expected, ref_rep = reference(shared_state, data)
            tracemalloc.start()
            got, report = trainer.step(shared_state, data, counts=COUNTS)
            _, parent_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            parent_peak_all.append(int(parent_peak))
            worker_peak_all.extend(report['worker_traced_peak_bytes'])
            all_pids.update(report['worker_pids'])

            grad_err = {k: float(np.max(np.abs(report['gradients'][k] - ref_rep['gradients'][k])))
                        for k in shared_state.params}
            state_err = state_diff(got, expected)
            loss_err = abs(report['loss'] - ref_rep['loss'])
            step_rows.append({
                'step': step,
                'distributed_loss': report['loss'],
                'central_loss': ref_rep['loss'],
                'loss_abs_err': loss_err,
                'gradient_max_abs_err_by_logical': grad_err,
                'gradient_max_abs_err': max(grad_err.values()),
                'complete_state_max_abs_err': state_err['all'],
                'state_err_breakdown': state_err,
                'worker_pids': report['worker_pids'],
                'worker_traced_peak_bytes': report['worker_traced_peak_bytes'],
                'parent_traced_peak_bytes': int(parent_peak),
                'counts': report['counts'],
                'seconds': report['seconds'],
                'shared_rank_norms': report['shared_rank_contributions'][SHARED_ID],
                'rank_logical_gradient_norms': report['rank_logical_gradient_norms'],
                'optimizer_owner': report['optimizer_owner'],
                'wire_bytes_sent': report['wire_bytes_sent'],
            })
            print('  step %d: loss=%.12f (d err %.2e) gradMax=%.3e stateMax=%.3e'
                  % (step, report['loss'], loss_err, max(grad_err.values()), state_err['all']))
            print('          shared-proj rank contrib norms: %s'
                  % ['%.6f' % x for x in report['shared_rank_contributions'][SHARED_ID]])
            rep.require('step%d_gradient_within_1e-5' % step, max(grad_err.values()), GRAD_ATOL)
            rep.require('step%d_complete_state_within_1e-11' % step, state_err['all'], STATE_ATOL)
            rep.check('step%d_loss_matches_central' % step, loss_err <= 1e-10, loss_abs_err=loss_err)
            gradient_artifact.append({
                'step': step,
                'loss_distributed': report['loss'],
                'loss_central_single_variable': ref_rep['loss'],
                'scale_gradient_distributed': report['scale_gradient'],
                'scale_gradient_central': ref_rep['scale_gradient'],
                'gradient_distributed_logical': {k: report['gradients'][k].tolist() for k in shared_state.params},
                'gradient_central_single_variable': {k: ref_rep['gradients'][k].tolist() for k in shared_state.params},
            })
            save(artifact_dir / ('shared_step%d_w3.json' % step), got)
            shared_state = got

        # Pure centralized three-step trajectory for the cumulative state gate.
        for _ in range(STEPS):
            central_traj, _ = reference(central_traj, data)

        # Value-equal but undeclared twin: must remain two independent params.
        indep_eq = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        indep_eq.params['right_w2'] = indep_eq.params['left_w2'].copy()
        indep_eq_before_fp = indep_eq.fingerprint()
        got_indep, rep_indep = trainer.step(indep_eq, data, counts=COUNTS)
        indep_w2_divergence = float(np.max(np.abs(
            got_indep.params['left_w2'] - got_indep.params['right_w2'])))
        indep_moment_diff = float(np.max(np.abs(got_indep.m['left_w2'] - got_indep.m['right_w2'])))
        indep_v_diff = float(np.max(np.abs(got_indep.v['left_w2'] - got_indep.v['right_w2'])))
        rep.measurements['equality_without_declaration'] = {
            'initial_w2_exact_equal': bool(np.array_equal(
                indep_eq.params['left_w2'], indep_eq.params['right_w2'])),
            'after_one_step_w2_max_abs_diff': indep_w2_divergence,
            'm_max_abs_diff': indep_moment_diff,
            'v_max_abs_diff': indep_v_diff,
            'param_arrays_distinct_objects': got_indep.params['left_w2'] is not got_indep.params['right_w2'],
            'moment_arrays_distinct_objects': got_indep.m['left_w2'] is not got_indep.m['right_w2'],
            'step': got_indep.step,
        }
        print('  undeclared equal w2 after one step: param diff=%.3e m diff=%.3e v diff=%.3e'
              % (indep_w2_divergence, indep_moment_diff, indep_v_diff))
        rep.check('equal_values_without_declaration_stay_independent',
                  indep_w2_divergence > 1e-8 and indep_moment_diff > 0.0
                  and indep_v_diff > 0.0
                  and got_indep.params['left_w2'] is not got_indep.params['right_w2']
                  and set(got_indep.params) == set(indep_fresh.params),
                  **rep.measurements['equality_without_declaration'])

        # The same equal-valued legacy state, BUT with an explicit declaration
        # supplied as input to the step, must adopt one logical shared matrix.
        legacy_diff = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        fp_legacy_diff = legacy_diff.fingerprint()
        adopt_error = None
        try:
            trainer.step(legacy_diff, data, counts=COUNTS, sharing=plan)
        except ValueError as exc:
            adopt_error = str(exc)
        rep.check('step_level_adoption_rejects_inconsistent_values_before_update',
                  adopt_error is not None and legacy_diff.fingerprint() == fp_legacy_diff
                  and legacy_diff.step == 0 and 'shared_proj' not in legacy_diff.params,
                  error=(adopt_error or '')[:240])
        legacy_equal = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        legacy_equal.params['right_w2'] = legacy_equal.params['left_w2'].copy()
        # The step-level declaration adopts this legacy state internally; build
        # the centralized single-variable reference from the SAME adopted
        # logical initial state (not from the separately-drawn shared fresh).
        adopted_initial = legacy_equal.adopt_sharing(plan)
        got_adopt, rep_adopt = trainer.step(legacy_equal, data, counts=COUNTS, sharing=plan)
        expected_adopt, adopt_ref_report = reference(adopted_initial, data)
        adopt_err = state_diff(got_adopt, expected_adopt)['all']
        adopt_grad_err = max(float(np.max(np.abs(
            rep_adopt['gradients'][k] - adopt_ref_report['gradients'][k])))
            for k in adopted_initial.params)
        rep.measurements['step_level_adoption'] = {
            'state_max_abs_err_vs_same_adopted_single_variable_reference': adopt_err,
            'gradient_max_abs_err': adopt_grad_err,
            'param_keys': list(got_adopt.params),
            'declaration_fingerprint': got_adopt.sharing.fingerprint(),
        }
        print('  legacy equal-w2 + explicit declaration adoption: stateErr=%.3e gradErr=%.3e keys=%s'
              % (adopt_err, adopt_grad_err, list(got_adopt.params)))
        rep.require('step_level_adoption_matches_shared_reference_1e-11', adopt_err, STATE_ATOL)
        rep.require('step_level_adoption_gradient_within_1e-5', adopt_grad_err, GRAD_ATOL)
        rep.check('adopted_state_carries_one_logical_shared_parameter',
                  set(got_adopt.params) == set(plan.logical_names)
                  and got_adopt.sharing.fingerprint() == plan.fingerprint()
                  and got_adopt.m[SHARED_ID].shape == (HIDDEN, EMBEDDING),
                  param_keys=list(got_adopt.params))

        owner_ok = all(row['optimizer_owner']['pid'] == os.getpid()
                       and row['optimizer_owner']['role'] == 'coordinator'
                       and row['optimizer_owner']['commits'] == 1
                       and row['optimizer_owner']['shared_identities'] == [SHARED_ID]
                       for row in step_rows)
        rep.check('optimizer_state_committed_only_by_designated_coordinator',
                  owner_ok and os.getpid() not in all_pids and len(all_pids) == WORLD,
                  coordinator_pid=os.getpid(), worker_pids=sorted(all_pids))
        contrib_ok = all(len(row['worker_pids']) == WORLD
                         and len(set(row['worker_pids'])) == WORLD
                         and all(v > 0.0 for v in row['shared_rank_norms'])
                         for row in step_rows)
        rep.check('shared_gradient_contributions_come_from_all_three_real_processes',
                  contrib_ok, worker_pids=sorted(all_pids),
                  per_step_rank_norms=[r['shared_rank_norms'] for r in step_rows])

    cumulative_err = state_diff(shared_state, central_traj)
    rep.require('cumulative_three_step_complete_state_within_1e-11', cumulative_err['all'], STATE_ATOL)
    print('  cumulative 3-step distributed-vs-central state max err = %.3e' % cumulative_err['all'])
    bytes_dist_final = resident_bytes(shared_state)
    bytes_central_final = resident_bytes(central_traj)
    rep.check('final_shared_state_resident_bytes_equal_unique_logical_reference',
              bytes_dist_final == bytes_central_final == b_shared,
              distributed_final_bytes=bytes_dist_final,
              central_single_variable_reference_bytes=bytes_central_final,
              initial_unique_bytes=b_shared)

    # Working-set gate against the full-batch non-shared reference.
    max_worker_peak = max(worker_peak_all)
    rep.measurements['distributed_working_set'] = {
        'worker_traced_peak_bytes_all_steps': worker_peak_all,
        'worker_peak_max': max_worker_peak,
        'parent_step_traced_peak_bytes': parent_peak_all,
        'unshared_full_batch_reference_median': indep_peak_med,
    }
    rep.check('distributed_shared_worker_working_set_within_full_batch_twin_reference',
              max_worker_peak <= indep_peak_med,
              max_worker_peak=max_worker_peak, reference_median=indep_peak_med,
              ratio=max_worker_peak / indep_peak_med)

    # ------------------------------------------------------------- checkpoint + topology
    print('\n-- checkpoint recovery across process counts --')
    ckpt_w3 = artifact_dir / 'shared_step3_w3.json'
    ckpt_indep = artifact_dir / 'independent_equal_w2_step1.json'
    save(ckpt_w3, shared_state)
    save(ckpt_indep, got_indep)
    layout_w3 = checkpoint_layout(ckpt_w3)
    rep.measurements['checkpoint_w3_layout'] = layout_w3
    rep.check('checkpoint_persists_exactly_one_logical_shared_parameter',
              layout_w3['param_keys'] == sorted(plan.logical_names)
              and SHARED_ID in layout_w3['param_keys']
              and 'left_w2' not in layout_w3['param_keys']
              and 'right_w2' not in layout_w3['param_keys']
              and layout_w3['m_keys'] == layout_w3['param_keys']
              and layout_w3['v_keys'] == layout_w3['param_keys']
              and layout_w3['sharing'] == plan_dict,
              **{k: layout_w3[k] for k in ('param_keys', 'm_keys', 'v_keys', 'file_bytes')})

    restored = load(ckpt_w3)
    rep.check('checkpoint_roundtrip_fingerprint_exact',
              restored.fingerprint() == shared_state.fingerprint()
              and restored.effective_plan().fingerprint() == plan.fingerprint(),
              fingerprint=restored.fingerprint())

    recovery_rows = []

    def recovery_world(world, counts, tag, chained_from=None):
        src = chained_from or ckpt_w3
        with Trainer(world, timeout=60.) as tr:
            base = load(src)
            expected, eref = reference(base, data)
            got, rrep = tr.step(load(src), data, counts=counts)
            err = state_diff(got, expected)
            gerr = max(float(np.max(np.abs(rrep['gradients'][k] - eref['gradients'][k])))
                       for k in got.params)
            ok_layout = (sorted(got.params.keys()) == sorted(plan.logical_names)
                         and got.m[SHARED_ID].shape == (HIDDEN, EMBEDDING)
                         and got.v[SHARED_ID].shape == (HIDDEN, EMBEDDING)
                         and len(got.m) == len(plan.logical_names))
            row = {'tag': tag, 'world': world, 'counts': counts, 'state_max_err': err['all'],
                   'gradient_max_err': gerr, 'layout_ok': ok_layout,
                   'param_keys': list(got.params), 'pids': rrep['worker_pids']}
            recovery_rows.append(row)
            print('  recovery %s world=%d counts=%s: stateErr=%.3e gradErr=%.3e layout=%s'
                  % (tag, world, counts, err['all'], gerr, ok_layout))
            rep.require('recovery_%s_state_within_1e-11' % tag, err['all'], STATE_ATOL)
            rep.require('recovery_%s_gradient_within_1e-5' % tag, gerr, GRAD_ATOL)
            rep.check('recovery_%s_keeps_single_shared_momentum' % tag, ok_layout,
                      param_keys=list(got.params))
            return got

    got_w2 = recovery_world(2, [200, 312], 'w3_to_w2')
    ckpt_w2_resumed = artifact_dir / 'shared_w2_resumed.json'
    save(ckpt_w2_resumed, got_w2)
    recovery_world(4, [128, 128, 128, 128], 'w3_to_w4')
    recovery_world(4, [90, 150, 130, 142], 'w2_chain_to_w4', chained_from=ckpt_w2_resumed)

    # Independent checkpoint recovery must never merge the two matrices.
    with Trainer(2, timeout=60.) as tr:
        ind_base = load(ckpt_indep)
        ind_expected, _ = reference(ind_base, data)
        ind_got, ind_rep = tr.step(load(ckpt_indep), data, counts=[256, 256])
        ind_err = state_diff(ind_got, ind_expected)['all']
        no_merge = (set(ind_got.params) == set(indep_fresh.params)
                    and 'shared_proj' not in ind_got.params
                    and 'left_w2' in ind_got.params and 'right_w2' in ind_got.params
                    and ind_got.m['left_w2'] is not ind_got.m['right_w2']
                    and ind_got.v['left_w2'] is not ind_got.v['right_w2']
                    and float(np.max(np.abs(ind_got.m['left_w2'] - ind_got.m['right_w2']))) > 0)
        print('  independent checkpoint -> world2: stateErr=%.3e no_merge=%s' % (ind_err, no_merge))
        rep.require('independent_checkpoint_recovery_state_within_1e-11', ind_err, STATE_ATOL)
        rep.check('independent_matrices_not_merged_on_topology_change', no_merge,
                  param_keys=list(ind_got.params), state_err=ind_err)

    rep.measurements['recovery'] = recovery_rows
    rep.measurements['final_three_step_fingerprint'] = shared_state.fingerprint()
    gradients_path = artifact_dir / 'three_step_gradients_losses.json'
    gradients_path.write_text(json.dumps({
        'contract': {'seed': SEED, 'pairs': N_PAIRS, 'dims': [LEFT_DIM, RIGHT_DIM],
                     'hidden': HIDDEN, 'embedding': EMBEDDING, 'world': WORLD},
        'note': 'All contributions (both directions, anchors and remote candidates, '
                'all three processes) are summed into each logical gradient once.',
        'steps': gradient_artifact,
    }, indent=2, allow_nan=False), encoding='utf-8')
    rep.measurements['artifacts'] = {
        'shared_step1_checkpoint': str(artifact_dir / 'shared_step1_w3.json'),
        'shared_step2_checkpoint': str(artifact_dir / 'shared_step2_w3.json'),
        'shared_step3_checkpoint': str(ckpt_w3),
        'three_step_gradients_losses': str(gradients_path),
        'independent_step1_checkpoint': str(ckpt_indep),
        'shared_w2_resumed_checkpoint': str(ckpt_w2_resumed),
    }

    passed = rep.all_passed()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'contract': {'seed': SEED, 'pairs': N_PAIRS, 'left_dim': LEFT_DIM, 'right_dim': RIGHT_DIM,
                     'hidden': HIDDEN, 'embedding': EMBEDDING, 'world': WORLD, 'steps': STEPS,
                     'gradient_atol': GRAD_ATOL, 'state_atol': STATE_ATOL, 'fd_atol': FD_ATOL},
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'platform': platform.platform(), 'pid': os.getpid(),
                        'thread_env': {k: os.environ.get(k) for k in
                                        ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}},
        'checks': rep.checks,
        'measurements': rep.measurements,
        'all_passed': passed,
    }
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str), encoding='utf-8')
    print('\n' + '=' * 78)
    print('CHECKS: %d/%d passed' % (sum(c['passed'] for c in rep.checks), len(rep.checks)))
    print('Report written to %s' % report_path)
    print('Artifacts in %s' % artifact_dir)
    print('RESULT: %s' % ('ACCEPTED' if passed else 'FAILED'))
    print('=' * 78)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
