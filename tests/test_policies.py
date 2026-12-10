"""Phase 2 policies (runner/policies.py) against the fake server: every task completes with exact
outputs, the KV pool is never overcommitted, cache accounting stays exact, and each mechanism fires."""
from __future__ import annotations

import asyncio

import pytest

from runner.agent import run_closed
from runner.policies import MemoryAwarePolicy
from runner.scheduler import FifoPolicy, Scheduler
from test_scheduler import FakeClient, FakeCorpus, make_task


def run(tasks, policy, k, n_agents, pool, latency=0.01):
    client = FakeClient(latency=latency, pool=pool)  # asserts sum of slot KV <= pool on every request
    reqs, recs, peak_active = [], [], [0]

    async def go():
        sched = Scheduler(client, k, policy, kv_budget=pool)
        orig = sched._pump

        def pump():
            orig()
            peak_active[0] = max(peak_active[0], len(sched.task_slot))
            assert sched.kv_reserved <= pool
            assert sum(s.kv_tokens for s in sched.slots) <= sched.kv_reserved or not sched.task_res

        sched._pump = pump
        await run_closed(tasks, n_agents, sched=sched, corpus=FakeCorpus(), prefix_ids=[1, 2, 3, 4],
                         deadline_s=60.0, log_request=reqs.append, log_task=recs.append)
        await sched.drain()
        return sched

    sched = asyncio.run(go())
    assert sorted(r["task_id"] for r in recs) == sorted(t["task_id"] for t in tasks)
    assert all(r["status"] == "ok" and r["steps_done"] == r["steps_planned"] for r in recs), recs
    assert all(r["generated_tokens"] == r["n_predict"] for r in reqs)
    # the runner's cache bookkeeping matches what the (fake) server actually had cached
    assert all(r["cached_tokens"] == r["cache_expected"] for r in reqs), \
        [(r["task_id"], r["step"], r["cached_tokens"], r["cache_expected"]) for r in reqs]
    assert sched.kv_reserved == 0 and not sched.task_res
    return client, sched, reqs, recs, peak_active[0]


def test_p2_releases_only_long_tool_calls():
    # ttl = 2 * ~40 tokens / 5500 tok/s ~ 15 ms: 1 ms tool calls keep their slot, 80 ms ones lose it
    short = [make_task(i, delay=0.001) for i in range(4)]
    long_ = [make_task(10 + i, delay=0.08) for i in range(4)]
    _, s_short, reqs_s, _, _ = run(short, MemoryAwarePolicy(usage=False, ttl_beta=2.0), k=2, n_agents=4, pool=4000)
    _, s_long, reqs_l, _, _ = run(long_, MemoryAwarePolicy(usage=False, ttl_beta=2.0), k=2, n_agents=4, pool=4000)
    st_s, st_l = s_short.policy.stats, s_long.policy.stats
    assert st_s["ttl_releases"] == 0
    assert st_l["ttl_releases"] == st_l["ttl_set"] == 8          # every tool call outlived its TTL
    assert all(r["cache_expected"] == 0 for r in reqs_l if r["step"] > 0)   # recomputed after release
    assert any(r["cache_expected"] > 0 for r in reqs_s if r["step"] > 0)    # kept its cache


def test_p2_admits_beyond_k_while_tasks_wait_on_tools():
    tasks = [make_task(i, delay=0.05) for i in range(8)]
    _, _, _, _, peak_fifo = run(tasks, FifoPolicy("pinned"), k=2, n_agents=8, pool=4000)
    _, sched, _, _, peak_p2 = run(tasks, MemoryAwarePolicy(usage=False, ttl_beta=0.5), k=2, n_agents=8, pool=4000)
    assert peak_fifo <= 2 < peak_p2
    assert sched.max_inflight <= 2


def test_p1_admits_more_than_peak_reservation_allows():
    # peak per task = 24 + 2*(5+8) + 5 = 55 tokens; pool 150 -> FIFO fits 2 tasks, usage-based more
    tasks = [make_task(i, delay=0.02) for i in range(8)]
    _, s_fifo, _, _, peak_fifo = run(tasks, FifoPolicy("pinned"), k=8, n_agents=8, pool=150)
    _, s_p1, _, _, peak_p1 = run(tasks, MemoryAwarePolicy(usage=True, ttl_beta=None, headroom=0), k=8,
                                 n_agents=8, pool=150)
    assert peak_fifo == 2 and peak_p1 > 2
    assert s_p1.max_kv_reserved <= 150


def test_p1_breaks_reservation_deadlock_by_evicting_youngest():
    # pool 120, headroom 0: several tasks admitted on their first step cannot all grow to their peak (55)
    tasks = [make_task(i, steps=4, delay=0.0) for i in range(6)]
    _, sched, reqs, _, _ = run(tasks, MemoryAwarePolicy(usage=True, ttl_beta=None, headroom=0), k=6,
                               n_agents=6, pool=120)
    st = sched.policy.describe()["stats"]
    assert st["growth_blocked_requests"] > 0
    assert st["evictions"] > 0
    assert sched.erase_failures == []


def test_p12_combines_both():
    tasks = [make_task(i, delay=0.06) for i in range(8)]
    _, sched, _, _, _ = run(tasks, MemoryAwarePolicy(usage=True, ttl_beta=0.5, headroom=0), k=3,
                            n_agents=8, pool=150)
    st = sched.policy.stats
    assert st["ttl_releases"] > 0
    assert sched.max_kv_reserved <= 150


def test_task_larger_than_pool_is_rejected_like_baseline():
    big = make_task(0, init=500)
    pol = MemoryAwarePolicy(usage=True, ttl_beta=None)
    sched = Scheduler(FakeClient(pool=300), 2, pol, kv_budget=300)
    assert pol.reserve_tokens(big, sched) == big["peak_ctx_tokens"] > 300


@pytest.mark.parametrize("name", ["p1", "p2", "p12"])
def test_runconfig_registers_policies(name, tmp_path):
    from runner.run import POLICIES, RunConfig
    cfg = RunConfig(workload="w_s1", policy=name, k=8, pool=65536)
    assert POLICIES[name](cfg).name == name
    d = cfg.default_dir(tmp_path).parent.name
    assert d.startswith(f"{name}-") and ("_ttl2" in d) == (name != "p1") and ("_h1024" in d) == (name != "p2")
