"""Controlled single-variable counterfactual switch ablation (w_cf=0 vs w_cf=1.25) on the remote server.

Executes under the exact same frozen `queued_joint_rl_v2_20261106` codebase, starting from the
exact same Iteration-0 distilled checkpoints (`models_iter/iter_0/{arm}/{parent}.pkl.gz`),
without modifying any file in `RL_SOURCE_FILES` or touching the main 17-arm model directory.

Evaluates two controlled `w_cf = 0` regimes across all 3 warm-start architectures x 3 parent lineages:
1. `cf0_ep4` (Strict single-switch off): `cf_stride=0, cf_weight=0.0, ppo_epochs=4` (identical
   hyperparameters to Table 5-2 warm-start fine-tuning except disabling counterfactual rollouts).
2. `cf0_ep8` (Equal-gradient-budget control): `cf_stride=0, cf_weight=0.0, ppo_epochs=8` (~304
   actor mini-batch updates/iter, matching/exceeding the ~292 updates/iter of `w_cf=1.25`).

Also audits all saved `rl_rollouts` in `queued_joint_rl_v2_20261106` to record the empirical range
of `|log pi_theta - log pi_old|` and verify whether the `[-20, 20]` clamp saturation ever triggered.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import sys
import time

if __name__ == '__main__':
    for env_key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[env_key] = '1'

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from marl_models.queued_joint_rl import (
    _log_softmax,
    ppo_update_actor_critic,
    rl_actor_forward,
)
try:
    from paths import REPO_ROOT
except ImportError:
    REPO_ROOT = Path(__file__).resolve().parents[2]
from scripts.analysis import queued_waiting_rescue as prototype
from scripts.analysis.queued_joint_rl_experiment import (
    FINETUNED_RL_ARMS,
    PPO_ITERATIONS,
    ROLLOUT_REPS,
    TRAIN_R1_WORKLOADS,
    TRAIN_R2_WORKLOADS,
    VAL_WORKLOADS,
)
from scripts.analysis.queued_waiting_rescue import quality_details
from scripts.analysis.review_queued_joint_rl import (
    COMPARISON_PAIRS,
    CONFIRMATION_WORKLOADS,
    PRIMARY_FAMILY_SIZE,
    RL_SOURCE_FILES,
    paired_bootstrap,
    sha256_file,
    summarize_records,
)
from utils.queued_arrival_adaptation import RateHistory
from utils.queued_joint_rl import (
    RL_REVISION,
    collect_rl_episode,
    rl_actor_step,
    rl_mode_for_arm,
)
from utils.queued_taskset_closed_loop import cohort_statistics

t = prototype.t
ABLATION_REVISION = 'queued_cf0_controlled_ablation_20261212'
VARIANTS = {
    'cf0_ep4': dict(ppo_epochs=4, cf_stride=0, cf_weight=0.0, description='Strict single-variable switch off (4 actor epochs)'),
    'cf0_ep8': dict(ppo_epochs=8, cf_stride=0, cf_weight=0.0, description='Equal actor update-step budget control (8 actor epochs)'),
}
ARM_LABELS = {
    'decomposed_rl_finetuned': 'Decomposed fine-tuning',
    'joint_no_expectation_rl_finetuned': 'Joint fine-tuning (no expectation vector)',
    'joint_rl_finetuned': 'Joint fine-tuning (full dual-branch)',
}
DISTILLED_START_FOR_ARM = {
    'decomposed_rl_finetuned': 'decomposed_distilled',
    'joint_no_expectation_rl_finetuned': 'joint_distilled',
    'joint_rl_finetuned': 'joint_distilled',
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main_v2_dir(root: Path) -> Path:
    return root / 'results/chapter5_dynamic_service_20261028' / RL_REVISION


def ablation_dir(root: Path) -> Path:
    return root / 'results/chapter5_dynamic_service_20261028' / ABLATION_REVISION


def iter_ckpt(root: Path, variant: str, iteration: int, base_arm: str, parent: int) -> Path:
    if iteration == 0:
        return main_v2_dir(root) / 'models_iter/iter_0' / base_arm / f'{parent}.pkl.gz'
    return ablation_dir(root) / 'models_iter' / variant / f'iter_{iteration}' / base_arm / f'{parent}.pkl.gz'


def selected_ckpt(root: Path, variant: str, base_arm: str, parent: int) -> Path:
    return ablation_dir(root) / 'models' / variant / base_arm / f'{parent}.pkl.gz'


def dispatch_pool(root: Path, label: str, worker_fn, jobs: list[tuple]) -> dict:
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else list(range(os.cpu_count() or 1))
    started = time.perf_counter()
    records = []
    with ProcessPoolExecutor(
        max_workers=min(len(cpus), max(1, len(jobs))),
        mp_context=mp.get_context('spawn'),
        initializer=prototype.previous.validation.init_worker,
        initargs=(cpus,),
    ) as pool:
        futures = [pool.submit(worker_fn, (str(root),) + tuple(job)) for job in jobs]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 16 == 0 or len(records) == len(jobs):
                print(label, len(records), '/', len(jobs), flush=True)
    return dict(
        tasks=len(jobs),
        wall_seconds=time.perf_counter() - started,
        worker_cpu_seconds=sum(r['cpu_seconds'] for r in records),
        records=records,
    )


def rollout_worker(payload: tuple) -> dict:
    root_s, variant, iteration, base_arm, parent, workload, rollout_rep = payload
    started = time.perf_counter()
    cpu = time.process_time()
    root = Path(root_s)
    dest = ablation_dir(root) / 'rl_rollouts' / variant / f'iter_{iteration}' / base_arm / f'{parent}_{workload}_{rollout_rep}.pkl.gz'
    if dest.exists():
        saved_ep = prototype.previous.saved(dest)
        return dict(
            seconds=0.0,
            cpu_seconds=0.0,
            result=dict(variant=variant, iteration=iteration, arm=base_arm, parent=parent, dsr=saved_ep['summary']['dsr']),
        )

    tape = t.RecoveryScenario(workload, 'burst', 'normal', 0.6)
    proposer = t.parent(root, parent)
    score_model = prototype.previous.old.scorer(str(root), 'reg', 'joint', parent * 2)
    mode = rl_mode_for_arm(base_arm)
    prev_model = prototype.previous.saved(iter_ckpt(root, variant, iteration - 1, base_arm, parent))
    ref_model = prototype.previous.saved(iter_ckpt(root, variant, 0, base_arm, parent))

    steps, summary = collect_rl_episode(
        root,
        prototype,
        proposer,
        score_model,
        tape,
        prev_model,
        mode=mode,
        parent=parent,
        workload=workload,
        iteration=iteration,
        rollout_rep=rollout_rep,
        ref_model=ref_model,
        gamma=0.85,
        lambda_expired=0.65,
        cf_stride=0,
    )
    prototype.previous.dump(dest, dict(steps=steps, summary=summary))
    return dict(
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu,
        result=dict(variant=variant, iteration=iteration, arm=base_arm, parent=parent, dsr=summary['dsr']),
    )


def fit_worker(payload: tuple) -> dict:
    root_s, variant, iteration, base_arm, parent = payload
    started = time.perf_counter()
    cpu = time.process_time()
    root = Path(root_s)
    cfg = VARIANTS[variant]
    dest = iter_ckpt(root, variant, iteration, base_arm, parent)
    stat_dest = ablation_dir(root) / 'rl_curves' / variant / f'iter_{iteration}_{base_arm}_{parent}.json'
    if dest.exists() and stat_dest.exists():
        info = json.loads(stat_dest.read_text(encoding='utf-8'))
        return dict(seconds=0.0, cpu_seconds=0.0, result=info['stats'])

    workloads = TRAIN_R1_WORKLOADS if iteration in (1, 3) else TRAIN_R2_WORKLOADS
    episodes = []
    rollout_dsrs = []
    for w in workloads:
        for rep in ROLLOUT_REPS:
            ep_data = prototype.previous.saved(
                ablation_dir(root) / 'rl_rollouts' / variant / f'iter_{iteration}' / base_arm / f'{parent}_{w}_{rep}.pkl.gz'
            )
            episodes.append(ep_data['steps'])
            rollout_dsrs.append(float(ep_data['summary']['dsr']))

    prev_model = prototype.previous.saved(iter_ckpt(root, variant, iteration - 1, base_arm, parent))
    mode = rl_mode_for_arm(base_arm)
    updated, stats = ppo_update_actor_critic(
        episodes,
        prev_model,
        mode=mode,
        ppo_epochs=int(cfg['ppo_epochs']),
        critic_epochs=8,
        batch_size=64,
        actor_lr=0.0025,
        critic_lr=0.008,
        clip_eps=0.20,
        ent_coef=0.0005,
        kl_coef=0.015,
        gamma=0.85,
        gae_lambda=0.90,
        cf_weight=0.0,
        seed=t.seed(RL_REVISION, 'ppo_fit', iteration, base_arm, parent),
    )
    stats['mean_rollout_dsr'] = float(np.mean(rollout_dsrs)) if rollout_dsrs else 0.0
    prototype.previous.dump(dest, updated)
    prototype.write(stat_dest, dict(variant=variant, iteration=iteration, arm=base_arm, parent=parent, stats=stats))
    return dict(
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu,
        result=stats,
    )


def val_worker(payload: tuple) -> dict:
    root_s, variant, iteration, base_arm, parent, workload = payload
    started = time.perf_counter()
    cpu = time.process_time()
    root = Path(root_s)
    dest = ablation_dir(root) / 'rl_val' / variant / f'iter_{iteration}' / base_arm / f'{parent}_{workload}.json'
    if dest.exists():
        existing = json.loads(dest.read_text(encoding='utf-8'))
        return dict(seconds=0.0, cpu_seconds=0.0, result=dict(dsr=existing['dsr']))

    tape = t.RecoveryScenario(workload, 'burst', 'normal', 0.6)
    proposer = t.parent(root, parent)
    score_model = prototype.previous.old.scorer(str(root), 'reg', 'joint', parent * 2)
    model = prototype.previous.saved(iter_ckpt(root, variant, iteration, base_arm, parent))

    total_counts: dict[str, int] = {}
    rep_dsrs = []
    for rep in (0, 1):
        engine = t.Engine(t.Protocol(), t.START, tape.ue_positions)
        adapter = t.LearningAdapter()
        temporal = RateHistory()
        while engine.t < 200 or engine.tasks:
            now = int(engine.t)
            assert now <= 204
            engine.add(tape.slot(now))
            engine.admit()
            obs = engine.observe()
            temporal.update(obs)
            step = rl_actor_step(
                root, prototype, proposer, score_model, obs, adapter, temporal,
                base_arm, model, parent, workload, rep, now,
            )
            engine.assign(step['plan'])
            engine.advance(step['motion'])
        audit = engine.audit()
        assert not engine.tasks and audit['status'] == 'PASS'
        rep_dsrs.append(float(engine.counts['success'] / max(1, engine.counts['generated'])))
        for k_cnt, v_cnt in engine.counts.items():
            total_counts[k_cnt] = total_counts.get(k_cnt, 0) + int(v_cnt)

    dsr = float(np.mean(rep_dsrs))
    prototype.write(dest, dict(variant=variant, iteration=iteration, arm=base_arm, parent=parent, workload=workload, counts=total_counts, dsr=dsr))
    return dict(
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu,
        result=dict(dsr=dsr),
    )


def select_models(root: Path) -> dict:
    summary = {}
    for variant in VARIANTS:
        v_sel = {}
        v_curves = {}
        for base_arm in FINETUNED_RL_ARMS:
            v_sel[base_arm] = {}
            for parent in range(3):
                best_iter = None
                best_key = None
                for it in PPO_ITERATIONS:
                    val_dsrs = []
                    for w in VAL_WORKLOADS:
                        v_rec = json.loads(
                            (ablation_dir(root) / 'rl_val' / variant / f'iter_{it}' / base_arm / f'{parent}_{w}.json').read_text(encoding='utf-8')
                        )
                        val_dsrs.append(float(v_rec['dsr']))
                    mean_val_dsr = float(np.mean(val_dsrs))
                    key = (round(mean_val_dsr, 6), int(it))
                    if best_key is None or key > best_key:
                        best_key = key
                        best_iter = it
                chosen = prototype.previous.saved(iter_ckpt(root, variant, best_iter, base_arm, parent))
                prototype.previous.dump(selected_ckpt(root, variant, base_arm, parent), chosen)
                v_sel[base_arm][str(parent)] = dict(selected_iteration=int(best_iter), val_dsr=float(best_key[0]))

            arm_curve = []
            v2_val0 = [
                float(json.loads((main_v2_dir(root) / 'rl_val/iter_0' / base_arm / f'{p}_{w}.json').read_text(encoding='utf-8'))['dsr'])
                for p in range(3) for w in VAL_WORKLOADS
            ]
            arm_curve.append(dict(iteration=0, validation_dsr=float(np.mean(v2_val0))))
            for it in PPO_ITERATIONS:
                val_dsrs = [
                    float(json.loads((ablation_dir(root) / 'rl_val' / variant / f'iter_{it}' / base_arm / f'{p}_{w}.json').read_text(encoding='utf-8'))['dsr'])
                    for p in range(3) for w in VAL_WORKLOADS
                ]
                it_stats = [
                    json.loads((ablation_dir(root) / 'rl_curves' / variant / f'iter_{it}_{base_arm}_{p}.json').read_text(encoding='utf-8'))['stats']
                    for p in range(3)
                ]
                arm_curve.append(dict(
                    iteration=it,
                    validation_dsr=float(np.mean(val_dsrs)),
                    actor_steps_mean=float(np.mean([s['actor_steps'] for s in it_stats])),
                    actor_transitions_mean=float(np.mean([s['actor_transitions'] for s in it_stats])),
                ))
            v_curves[base_arm] = arm_curve
        summary[variant] = dict(selected=v_sel, curves=v_curves)
    prototype.write(ablation_dir(root) / 'ablation_training_curves.json', summary)
    return summary


def eval_episode_worker(payload: tuple) -> dict:
    root_s, variant, base_arm, parent, workload, replica, freeze_sha, frozen_at_utc = payload
    started = time.perf_counter()
    cpu = time.process_time()
    root = Path(root_s)
    dest = ablation_dir(root) / 'confirmation' / variant / base_arm / f'{parent}_{workload}_{replica}.json'
    if dest.exists():
        existing = json.loads(dest.read_text(encoding='utf-8'))
        if (
            existing.get('freeze_manifest_sha256') == freeze_sha
            and str(existing.get('started_at_utc', '')) >= str(frozen_at_utc)
            and str(existing.get('completed_at_utc', '')) > str(existing.get('started_at_utc', ''))
        ):
            return dict(seconds=0.0, cpu_seconds=0.0, result=dict(success=existing['counts']['success']))

    started_at_utc = utc_now_iso()
    tape = t.RecoveryScenario(workload, 'burst', 'normal', 0.6)
    engine = t.Engine(t.Protocol(), t.START, tape.ue_positions)
    adapter = t.LearningAdapter()
    temporal = RateHistory()
    proposer = t.parent(root, parent)
    score_model = prototype.previous.old.scorer(str(root), 'reg', 'joint', parent * 2)
    model = prototype.previous.saved(selected_ckpt(root, variant, base_arm, parent))

    successes = []
    trajectory = []
    while engine.t < 200 or engine.tasks:
        now = int(engine.t)
        assert now <= 204
        engine.add(tape.slot(now))
        admitted = engine.admit()
        obs = engine.observe()
        temporal.update(obs)
        step = rl_actor_step(
            root, prototype, proposer, score_model, obs, adapter, temporal,
            base_arm, model, parent, workload, replica, now,
        )
        trajectory.append(dict(
            time=now,
            positions=list(engine.positions),
            motion=step['motion'],
            admitted=len(admitted),
            original_candidates=step['original_candidates'],
            candidates=step['candidates'],
            selected_new=step['selected_new'],
            metadata=step['metadata'],
            decision_seconds=step['decision_seconds'],
            deterministic_engine_steps=step['deterministic_engine_steps'],
            forecast_calls=step['forecast_calls'],
        ))
        engine.assign(step['plan'])
        successes.append(engine.advance(step['motion'])['success'])

    audit = engine.audit()
    counts = dict(engine.counts)
    assert not engine.tasks and audit['status'] == 'PASS'
    assert sum(successes) == counts.get('success', 0)
    assert counts['generated'] == counts.get('success', 0) + counts.get('expired', 0)
    completed_at_utc = utc_now_iso()

    record = dict(
        stage='confirmation',
        variant=variant,
        arm=base_arm,
        parent=parent,
        workload=workload,
        replica=replica,
        started_at_utc=started_at_utc,
        completed_at_utc=completed_at_utc,
        wall_elapsed_seconds=time.perf_counter() - started,
        freeze_manifest_sha256=freeze_sha,
        counts=counts,
        cohorts=cohort_statistics(engine.finished.values()),
        quality=quality_details(list(engine.finished.values())),
        successes=successes,
        trajectory=trajectory,
        fingerprint=tape.fingerprint,
        audit=audit,
    )
    prototype.write(dest, record)
    return dict(
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu,
        result=dict(success=counts['success']),
    )


def audit_log_ratio_bounds(root: Path) -> dict:
    """Audit max |log pi_new - old_logp| across all saved v2 training rollouts (Q10 verification)."""
    v2 = main_v2_dir(root)
    rollouts_root = v2 / 'rl_rollouts'
    if not rollouts_root.exists():
        return dict(available=False)

    max_abs_diff = 0.0
    clamp_20_triggers = 0
    old_lp_floor_triggers = 0
    total_checked = 0
    floor_lp = float(np.log(1e-12)) + 1e-12

    for rf in sorted(rollouts_root.glob('iter_*/*/*.pkl.gz')):
        parts = rf.parts
        iteration = int(parts[-3].split('_')[1])
        arm = parts[-2]
        parent = int(rf.name.split('_')[0])
        mode = rl_mode_for_arm(arm)
        post_model = prototype.previous.saved(v2 / 'models_iter' / f'iter_{iteration}' / arm / f'{parent}.pkl.gz')
        ep_data = prototype.previous.saved(rf)
        for s in ep_data['steps']:
            pa, pm, za, zm, *_ = rl_actor_forward(s['row'], post_model, mode=mode)
            log_p_joint = _log_softmax(za, axis=-1)[:, None] + _log_softmax(zm, axis=-1)
            entries = [(s['action_pair'], float(s['old_logp']))] + [
                (cf['action_pair'], float(cf['old_logp'])) for cf in s.get('cf_group', [])
            ]
            for (k_i, m_i), old_lp in entries:
                new_lp = float(log_p_joint[int(k_i), int(m_i)])
                d = abs(new_lp - old_lp)
                total_checked += 1
                if old_lp <= floor_lp:
                    old_lp_floor_triggers += 1
                if d > max_abs_diff:
                    max_abs_diff = d
                if d >= 20.0 - 1e-12:
                    clamp_20_triggers += 1

    return dict(
        available=True,
        checked_transitions=total_checked,
        max_abs_log_ratio_post_iter=max_abs_diff,
        clamp_20_triggers=clamp_20_triggers,
        old_logp_1e12_floor_triggers=old_lp_floor_triggers,
    )


def summarize_and_export(root: Path, freeze_sha: str, frozen_at_utc: str, training_summary: dict, log_ratio_audit: dict) -> dict:
    v2 = main_v2_dir(root)
    main_analysis = json.loads((v2 / 'confirmation_analysis.json').read_text(encoding='utf-8'))
    main_manifest_sha = sha256_file(v2 / 'freeze_manifest.json')
    main_frozen_at = json.loads((v2 / 'freeze_manifest.json').read_text(encoding='utf-8'))['frozen_at_utc']

    # Load main v2 records for the 3 fine-tuned arms and their distilled starts
    main_matrices = {}
    main_summaries = {}
    for arm in set(FINETUNED_RL_ARMS) | set(DISTILLED_START_FOR_ARM.values()) | {'joint_rl'}:
        rows = [
            json.loads(p.read_text(encoding='utf-8'))
            for p in sorted((v2 / 'confirmation' / arm).glob('*.json'))
        ]
        arr, summ = summarize_records(
            rows, CONFIRMATION_WORKLOADS, 2, arm=arm,
            expected_freeze_sha=main_manifest_sha, frozen_at_utc=main_frozen_at,
        )
        main_matrices[arm] = arr
        main_summaries[arm] = summ

    variant_results = {}
    for variant in VARIANTS:
        v_mat = {}
        v_sum = {}
        v_comp = {}
        for base_arm in FINETUNED_RL_ARMS:
            rows = [
                json.loads(p.read_text(encoding='utf-8'))
                for p in sorted((ablation_dir(root) / 'confirmation' / variant / base_arm).glob('*.json'))
            ]
            arr, summ = summarize_records(
                rows, CONFIRMATION_WORKLOADS, 2, arm=base_arm,
                expected_freeze_sha=freeze_sha, frozen_at_utc=frozen_at_utc,
            )
            assert np.array_equal(arr['all']['generated'], main_matrices[base_arm]['all']['generated'])
            v_mat[base_arm] = arr
            v_sum[base_arm] = summ

            start_arm = DISTILLED_START_FOR_ARM[base_arm]
            cf0_vs_start = paired_bootstrap(
                arr['all']['success'], arr['all']['generated'],
                main_matrices[start_arm]['all']['success'], main_matrices[start_arm]['all']['generated'],
                family_size=PRIMARY_FAMILY_SIZE,
                all_family_size=len(COMPARISON_PAIRS),
            )
            cf125_vs_cf0 = paired_bootstrap(
                main_matrices[base_arm]['all']['success'], main_matrices[base_arm]['all']['generated'],
                arr['all']['success'], arr['all']['generated'],
                family_size=PRIMARY_FAMILY_SIZE,
                all_family_size=len(COMPARISON_PAIRS),
            )
            cf125_vs_start = main_analysis['comparisons'][f'{base_arm}--{start_arm}']['all']['dsr']
            extra = {}
            if base_arm == 'joint_rl_finetuned':
                extra['cf0_vs_scratch_joint_rl'] = paired_bootstrap(
                    arr['all']['success'], arr['all']['generated'],
                    main_matrices['joint_rl']['all']['success'], main_matrices['joint_rl']['all']['generated'],
                    family_size=PRIMARY_FAMILY_SIZE,
                    all_family_size=len(COMPARISON_PAIRS),
                )
            v_comp[base_arm] = dict(
                distilled_start_arm=start_arm,
                cf0_vs_distilled_start=cf0_vs_start,
                cf125_vs_distilled_start=cf125_vs_start,
                cf125_minus_cf0_net_switch=cf125_vs_cf0,
                **extra,
            )
        variant_results[variant] = dict(
            config=VARIANTS[variant],
            summary=v_sum,
            comparisons=v_comp,
        )

    code_root = Path(__file__).resolve().parents[2]
    iter0_hashes = {
        f'{arm}/{p}': sha256_file(iter_ckpt(root, 'cf0_ep4', 0, arm, p))
        for arm in FINETUNED_RL_ARMS for p in range(3)
    }
    report = dict(
        status='PASS',
        revision=ABLATION_REVISION,
        linked_main_revision=RL_REVISION,
        linked_main_freeze_manifest_sha256=main_manifest_sha,
        ablation_freeze_manifest_sha256=freeze_sha,
        ablation_frozen_at_utc=frozen_at_utc,
        source_sha256={
            rel: sha256_file((code_root / rel) if (code_root / rel).exists() else (root / rel))
            for rel in RL_SOURCE_FILES
        },
        shared_iter0_checkpoint_sha256=iter0_hashes,
        workloads=list(CONFIRMATION_WORKLOADS),
        replicas=2,
        episodes_per_arm=48,
        training=training_summary,
        log_ratio_saturation_audit=log_ratio_audit,
        variants=variant_results,
    )
    out_json = ablation_dir(root) / 'cf0_ablation_confirmation_analysis.json'
    prototype.write(out_json, report)

    # Export clean CSV rows for `cf0_ep4` (primary single-switch ablation) with `cf0_ep8` columns included
    csv_lines = [
        'arm,label,episodes,generated,cf0_admitted,cf0_completed,cf0_dsr,cf0_admission_rate,cf0_conditional_dsr,'
        'cf035_admitted,cf035_completed,cf035_dsr,cf035_admission_rate,cf035_conditional_dsr,'
        'delta_completed,delta_dsr_pp,delta_ci95_low_pp,delta_ci95_high_pp,'
        'cf0_ep8_completed,cf0_ep8_dsr,delta_ep8_dsr_pp,delta_ep8_ci95_low_pp,delta_ep8_ci95_high_pp'
    ]
    for arm in FINETUNED_RL_ARMS:
        s0 = variant_results['cf0_ep4']['summary'][arm]['all']
        s8 = variant_results['cf0_ep8']['summary'][arm]['all']
        s1 = main_summaries[arm]['all']
        c4 = variant_results['cf0_ep4']['comparisons'][arm]['cf125_minus_cf0_net_switch']
        c8 = variant_results['cf0_ep8']['comparisons'][arm]['cf125_minus_cf0_net_switch']
        csv_lines.append(
            f"{arm},{ARM_LABELS[arm]},48,{s1['generated']},"
            f"{s0['admitted']},{s0['success']},{s0['dsr']},{s0['admission']},{s0['conditional']},"
            f"{s1['admitted']},{s1['success']},{s1['dsr']},{s1['admission']},{s1['conditional']},"
            f"{s1['success'] - s0['success']},{c4['mean'] * 100.0},{c4['ci95'][0] * 100.0},{c4['ci95'][1] * 100.0},"
            f"{s8['success']},{s8['dsr']},{c8['mean'] * 100.0},{c8['ci95'][0] * 100.0},{c8['ci95'][1] * 100.0}"
        )
    (ablation_dir(root) / 'cf0_ablation_summary.csv').write_text('\n'.join(csv_lines) + '\n', encoding='utf-8')
    return report


def main() -> None:
    if platform.system() != 'Linux':
        raise RuntimeError('Run heavy Chapter 5 ablation experiments on the remote Linux server only')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()

    code_root = Path(__file__).resolve().parents[2]
    v2 = main_v2_dir(root)
    assert (v2 / 'freeze_manifest.json').exists(), 'Run clean v2 main confirmation freeze before cf0 ablation'
    main_manifest = json.loads((v2 / 'freeze_manifest.json').read_text(encoding='utf-8'))
    for rel_path, expected_sha in main_manifest['source_sha256'].items():
        cand = (code_root / rel_path) if (code_root / rel_path).exists() else (root / rel_path)
        assert sha256_file(cand) == expected_sha, f'Source hash mismatch vs frozen main run: {rel_path}'

    for it in PPO_ITERATIONS:
        workloads = TRAIN_R1_WORKLOADS if it in (1, 3) else TRAIN_R2_WORKLOADS
        r_jobs = [
            (variant, it, arm, p, w, rep)
            for variant in VARIANTS
            for arm in FINETUNED_RL_ARMS
            for p in range(3)
            for w in workloads
            for rep in ROLLOUT_REPS
        ]
        dispatch_pool(root, f'cf0_rollout_iter_{it}', rollout_worker, r_jobs)

        f_jobs = [
            (variant, it, arm, p)
            for variant in VARIANTS
            for arm in FINETUNED_RL_ARMS
            for p in range(3)
        ]
        dispatch_pool(root, f'cf0_fit_iter_{it}', fit_worker, f_jobs)

        v_jobs = [
            (variant, it, arm, p, w)
            for variant in VARIANTS
            for arm in FINETUNED_RL_ARMS
            for p in range(3)
            for w in VAL_WORKLOADS
        ]
        dispatch_pool(root, f'cf0_val_iter_{it}', val_worker, v_jobs)

    training_summary = select_models(root)

    manifest_path = ablation_dir(root) / 'freeze_manifest.json'
    if manifest_path.exists():
        manifest_path.unlink()
    models_root = ablation_dir(root) / 'models'
    ablation_manifest = dict(
        revision=ABLATION_REVISION,
        linked_main_revision=RL_REVISION,
        frozen_at_utc=utc_now_iso(),
        confirmation_workloads=list(CONFIRMATION_WORKLOADS),
        variants=VARIANTS,
        source_sha256=main_manifest['source_sha256'],
        ablation_runner_sha256=sha256_file(Path(__file__)),
        model_sha256={
            str(p.relative_to(ablation_dir(root))).replace('\\', '/'): sha256_file(p)
            for p in sorted(models_root.rglob('*.pkl.gz'))
        },
    )
    prototype.write(manifest_path, ablation_manifest)
    freeze_sha = sha256_file(manifest_path)
    frozen_at_utc = ablation_manifest['frozen_at_utc']

    # Remove any stale confirmation records before frozen evaluation
    conf_root = ablation_dir(root) / 'confirmation'
    if conf_root.exists():
        shutil.rmtree(conf_root)

    eval_jobs = [
        (variant, arm, p, w, r, freeze_sha, frozen_at_utc)
        for variant in VARIANTS
        for arm in FINETUNED_RL_ARMS
        for p in range(3)
        for w in CONFIRMATION_WORKLOADS
        for r in (0, 1)
    ]
    dispatch_pool(root, 'cf0_confirmation', eval_episode_worker, eval_jobs)

    log_ratio_audit = audit_log_ratio_bounds(root)
    report = summarize_and_export(root, freeze_sha, frozen_at_utc, training_summary, log_ratio_audit)
    print('CF0 CONTROLLED ABLATION COMPLETE:', report['status'], flush=True)


if __name__ == '__main__':
    main()
