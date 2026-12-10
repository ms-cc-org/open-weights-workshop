# Facilitator plan and readiness

## Scope

Program lead: define objectives and audience, own the workshop repository, coordinate allocation and delivery, and approve participant materials. Technical lead: implement and document the environment and exercises, test on each approved system, measure capacity and usage, and present the participant walkthrough. CI partners: advise on system access, scheduling, deployment, queue capacity, and troubleshooting. Assign named owners and dates before delivery.

## Before announcing a hands-on format

- [ ] Confirm whether the second resource is NCSA Delta or DeltaAI and the exact active allocations, accounts, GPU partitions, and remaining service units.
- [ ] Confirm how 30–40 participants obtain ACCESS and system accounts and authorization, with deadlines and support contact.
- [ ] Ask PSC/NCSA/Purdue about GPU availability, reservations, concurrent job limits, allocation accounting and acceptable participant access. Never assume a shared allocation permits shared accounts.
- [ ] Choose one primary platform and a fallback; test end-to-end as an ordinary participant on each platform offered.
- [ ] Document actual package versions, environment, model staging, compute-node network access, GPU model, throughput and costs. Supply validated setup instructions.
- [ ] Decide independent GPU jobs versus an instructor-led demonstration or approved shared service. A public service requires additional security, access control and site approval and is outside this draft.
- [ ] Prepare captured results and a no-GPU walkthrough for queue or access delays. Run a rehearsal with a second facilitator.
- [ ] Confirm support coverage, accessibility, communication, registration capacity and cleanup.

## Technical walkthrough for the technical lead

Show the precise participant journey: sign-in and account selection; scheduler request; environment activation; model availability; generation; two benchmark runs; evaluation; and exit. Provide repository links, exact commands, observed results, outstanding issues and a proposed fix/owner for each. Show evidence from both systems if both will be offered.

## Capacity worksheet

Measure first: record job wall time (`sacct -j JOBID --format=JobID,Elapsed,State`), `peak_gpu_memory_gb` from the benchmark output, and SUs charged (`projects` on Bridges-2, `accounts` on Delta, `mybalance` on Anvil, before and after a test job).

### Measured (2026-12-03)

Workload: `Qwen/Qwen2.5-1.5B-Instruct`, 3 prompts × 3 repeats per run, 1 GPU. Raw evidence is on the `results-delta` and `results-anvil` branches under `results/raw/`.

| Measure | Delta | Anvil |
|---|---|---|
| Partition / GPU | `gpuA100x4-interactive`, A100-SXM4-40GB | `gpu`, A100-SXM4-40GB |
| Job tested | Interactive 24906790: 64, 128, bf16 and sampling runs | Batch 22542420: 64, 128 and bf16 runs plus summary |
| Wall time | 12m15s (session held at participant pace) | 1m34s (whole batch script) |
| Model load | 2.3–3.2 s | 11.3 s first (cold) load, ~2 s after |
| Generation speed | 38.7–43.6 tokens/s (median 42.5) | 43.3–44.0 tokens/s |
| `peak_gpu_memory_gb` | 3.10 (~8% of 40 GB) | 3.10 (~8% of 40 GB) |
| Queue wait | Interactive: 3 s. Batch 24907282: ~15h45m | Batch: ~4h54m. `ai` interactive 22313904: cancelled after 7 min without starting |
| Billing weight (`sacct` AllocTRES) | `billing=2000` interactive, `billing=1000` batch | `billing=1` |
| Allocation after tests | Delta GPU allocation: 94 of 100 h | Anvil GPU allocation: 98.6 of 100 SU (Anvil AI allocation: 250 SU unused) |

For planning:

- GPU compute for a participant is about 2 minutes. 
- The model uses about 3 GB of a 40 GB A100. We need to contact the providers if we can share GPUs among participants similar to VMs or several users per GPU before requesting 40 whole GPUs.
- The wait times are currently high, if possible we can make a reservation for either GPUs or interactive partitions. 
- Need to confirm the charging rate with both NCSA and Purdue. 
    - The balance drops (Delta 6 h, Anvil 1.4 SU on the account) are larger than the jobs listed above. Need to reconcile them with the sites before relying on per-job costs.

## Verification log

| Date | Resource/partition | Account approved | GPU | Environment | Model staged | Job and exercises tested | Issues/owner |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | Delta `gpuA100x4-interactive` (confirmed Delta, not DeltaAI) | Delta GPU allocation | A100-SXM4-40GB | `python/3.13.5-gcc13.3.1`, torch 2.15.0+cu132, transformers 4.57.6 (earlier pin; `requirements.txt` now pins torch 2.8.0, not yet re-run on Delta) | Project storage `hf-cache`, 2.9 GB, offline load OK | 24906790: benchmarks at 64 and 128 tokens, bf16, and sampling completed (36 records) | Batch 24907282 failed on a stray `<` in `WORKSHOP_ENV`. Fixed in `slurm/delta.sbatch` but not yet re-run. Owner: technical lead |
| 2026-12-03 | Anvil `gpu` | Anvil GPU allocation | A100-SXM4-40GB | `python/3.9.5`, torch 2.8.0+cu128, transformers 4.57.6 (matches `requirements.txt`) | Project storage `hf-cache`, 2.9 GB, offline load OK | 22542420: benchmarks at 64 and 128 tokens, bf16, and summary completed (27 records) | `requirements.txt` now uses these Anvil-validated pins for all sites. The validated venv was in a home directory; move it to project storage before going live. `gpu-debug` interactive not yet tested. Owner: technical lead |
| Pending | Bridges-2 | | | | | | Not tested. |

Not yet verified on any system: `scripts/run_inference.py`, the evaluation step by a participant, exit and cleanup, and access for an ordinary participant account (all tests used our allocations).
