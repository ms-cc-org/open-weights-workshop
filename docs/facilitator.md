# Facilitator plan and readiness

## Scope

Program lead: define objectives and audience, own the workshop repository, coordinate allocation and delivery, and approve participant materials. Technical lead: implement and document the environment and exercises, test on each approved system, measure capacity and usage, and present the participant walkthrough. CI partners: advise on system access, scheduling, deployment, queue capacity, and troubleshooting. Assign named owners and dates before delivery.

## Before announcing a hands-on format

- [ ] Confirm whether the second resource is NCSA Delta or DeltaAI and the exact active allocations, accounts, GPU partitions, and remaining service units.
- [ ] Confirm how 30–40 participants obtain ACCESS and system accounts and authorization, with deadlines and support contact.
- [ ] Ask PSC/NCSA about GPU availability, reservations, concurrent job limits, allocation accounting and acceptable participant access. Never assume a shared allocation permits shared accounts.
- [ ] Choose one primary platform and a fallback; test end-to-end as an ordinary participant on each platform offered.
- [ ] Document actual package versions, environment, model staging, compute-node network access, GPU model, throughput and costs. Supply validated setup instructions.
- [ ] Decide independent GPU jobs versus an instructor-led demonstration or approved shared service. A public service requires additional security, access control and site approval and is outside this draft.
- [ ] Prepare captured results and a no-GPU walkthrough for queue or access delays. Run a rehearsal with a second facilitator.
- [ ] Confirm support coverage, accessibility, communication, registration capacity and cleanup.

## Technical walkthrough for Pavan

Show the precise participant journey: sign-in and account selection; scheduler request; environment activation; model availability; generation; two benchmark runs; evaluation; and exit. Provide repository links, exact commands, observed results, outstanding issues and a proposed fix/owner for each. Show evidence from both systems if both will be offered.

## Capacity worksheet

Measure first: record job wall time (`sacct -j JOBID --format=JobID,Elapsed,State`), `peak_gpu_memory_gb` from the benchmark output, and SUs charged (`projects` on Bridges-2, `accounts` on Delta, before and after a test job).

Example only: 40 simultaneous participants × 1 GPU × 1.5 hours = 60 GPU-hours for the live portion. Add rehearsals, preparation and contingency separately. This does not establish that 40 GPUs are available simultaneously, that all users are authorized, or that 60 GPU-hours equals billed service units. Obtain site-specific accounting and feasibility confirmation.

## Verification log

| Date | Resource/partition | Account approved | GPU | Environment | Model staged | Job and exercises tested | Issues/owner |
|---|---|---|---|---|---|---|---|
| Pending | Bridges-2 | | | | | | |
| Pending | Delta (confirm) | | | | | | |
