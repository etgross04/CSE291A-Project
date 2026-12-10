"""Phase 2 memory-aware policies, plugged into runner/scheduler.py's Policy interface.

Phase 1 found two ways the shared KV pool limits completed work (report, Sec. 4):
  (a) idle agents (in a tool call) keep their KV and a slot: the KV slows every active request (E7) and
      the slot cannot serve anyone else; pinning wins for short tool calls and loses for long ones (E4);
  (b) admission reserves each task's declared peak, so ~36% of reserved KV is never used and agentic
      mixes run far below K (E2 timelines).

P2  idle-KV release (TTL).  A task keeps its slot and KV for a time-to-live after each request; if its
    tool call is still running when the TTL expires, its slot is erased and given up, and its next
    request is recomputed on whatever slot is free. The TTL never looks at the pre-generated delay:
        ttl = ttl_beta * (tokens in the task's KV) / PREFILL_TOK_S
    i.e. a multiple of what recomputing that context would cost (E1 cost model), a ski-rental rule:
    keep while waiting is cheap, release once waiting has cost about as much as recomputing would.
    Admission is bounded by the pool only (like `any`), not by owning a slot, so more tasks than K can
    overlap their tool calls; a slot is claimed when a task's request is placed on an unowned slot.
P1  usage-based reservation. A task reserves what its current request needs (prompt + n_predict, both
    known when the request is made) instead of its declared peak, and the reservation grows step by
    step. New tasks are admitted only with `headroom` tokens to spare and only while no admitted task is
    waiting to grow (ready agent steps come first); ready requests are served oldest task first. If
    nothing is running and every waiting request is blocked on growth (a reservation deadlock), the
    youngest task holding KV is evicted: its KV is erased, its reservation drops to 0, and it re-reserves
    and recomputes when it runs next. Safety: a task's KV never exceeds its reservation, so the pool
    can never overflow (no kv_exhausted), which E6 showed fails every in-flight request.
P12 both: P1 reservations, and a TTL release also returns the task's reservation to the pool.

The declared peak is used for one thing only, as in the baseline: a task whose peak exceeds the whole
pool is rejected at admission (ctx_overflow).
"""
from __future__ import annotations

import asyncio

from runner.scheduler import Admission, Policy, Request, Scheduler, SlotState

PREFILL_TOK_S = 5500.0  # E1: single-stream prefill on the pinned stack (5.3k-6.1k tok/s up to 8k tokens)


class MemoryAwarePolicy(Policy):
    def __init__(self, *, usage: bool, ttl_beta: float | None, headroom: int = 1024, ttl_min_s: float = 0.0):
        if not usage and ttl_beta is None:
            raise ValueError("use FifoPolicy for the baseline")
        self.usage = usage
        self.ttl_beta = ttl_beta
        self.dynamic_slots = ttl_beta is not None
        self.headroom = int(headroom)
        self.ttl_min_s = ttl_min_s
        self.name = "p12" if usage and ttl_beta is not None else ("p1" if usage else "p2")
        self.info: dict[str, dict] = {}       # task_id -> {"seq": admission order, "steps": n}
        self.gen: dict[str, int] = {}         # task_id -> requests submitted (a TTL is valid for one gen)
        self.releasing: set[str] = set()      # tasks whose KV is being erased
        self._blocked_reqs: set[int] = set()  # request seqs that ever waited for growth
        self._admitted = 0
        self.stats = {"ttl_set": 0, "ttl_releases": 0, "ttl_expired_late": 0, "evictions": 0,
                      "growth_blocked_requests": 0, "slot_claims": 0}

    # ---- admission ----
    def reserve_tokens(self, task: dict, sched: Scheduler) -> int:
        peak = int(task["peak_ctx_tokens"])
        if not self.usage or (sched.kv_budget is not None and peak > sched.kv_budget):
            return peak  # baseline reservation (P2), or rejected by the scheduler as > pool
        return int(task["prompt_tokens_per_step"][0]) + int(task["steps"][0]["out"])

    def pick_admission(self, waiting: list[Admission], sched: Scheduler) -> Admission | None:
        head = waiting[0]
        if self.usage:
            if self._any_blocked(sched):
                return None
            spare = self.headroom if sched.task_res else 0
            if sched.kv_budget is not None and sched.kv_reserved + head.need + spare > sched.kv_budget:
                return None
        elif not sched.kv_fits(head.need):
            return None
        if not self.dynamic_slots and not any(s.owner is None for s in sched.slots):
            return None
        return head

    def assign_slot(self, task: dict, sched: Scheduler) -> int | None:
        self._admitted += 1
        self.info[task["task_id"]] = {"seq": self._admitted, "steps": len(task["steps"])}
        if self.dynamic_slots:
            return None
        return next(s.id for s in sched.slots if s.owner is None)

    # ---- dispatch ----
    @staticmethod
    def _need(req: Request) -> int:
        return len(req.prompt_ids) + req.n_predict

    def _growth_fits(self, req: Request, sched: Scheduler) -> bool:
        delta = self._need(req) - sched.task_res.get(req.task_id, 0)
        return delta <= 0 or sched.kv_fits(delta)

    def _any_blocked(self, sched: Scheduler) -> bool:
        return any(not self._growth_fits(r, sched) for r in sched.ready)

    def order_ready(self, ready: list[Request], sched: Scheduler) -> list[Request]:
        if not self.usage:
            return ready
        return sorted(ready, key=lambda r: (self.info[r.task_id]["seq"], r.seq))

    def place_request(self, req: Request, free: list[SlotState], sched: Scheduler) -> SlotState | None:
        if req.task_id in self.releasing:
            return None
        if self.usage and not self._growth_fits(req, sched):
            self._blocked_reqs.add(req.seq)
            return None
        if req.pinned_slot is not None:
            return next((s for s in free if s.id == req.pinned_slot), None)
        unowned = [s for s in free if s.owner is None]
        own = next((s for s in unowned if s.last_task == req.task_id), None)
        return own or (unowned[0] if unowned else None)

    def on_place(self, req: Request, slot: SlotState, sched: Scheduler) -> None:
        tid = req.task_id
        if self.usage and self._need(req) > sched.task_res[tid]:
            sched.set_reservation(tid, self._need(req))
        if self.dynamic_slots and slot.owner is None:
            slot.owner = tid
            sched.task_slot[tid] = slot.id
            self.stats["slot_claims"] += 1

    def on_submit(self, req: Request, sched: Scheduler) -> None:
        self.gen[req.task_id] = self.gen.get(req.task_id, 0) + 1

    # ---- P2: TTL release ----
    def on_request_done(self, req: Request, res, sched: Scheduler) -> None:
        info = self.info.get(req.task_id)
        if self.ttl_beta is None or info is None or res.status != "ok" or req.step >= info["steps"] - 1:
            return  # no tool call follows (the task ends and its slot is erased by the scheduler)
        ctx = res.tokens_cached_after if res.tokens_cached_after is not None else len(req.prompt_ids)
        ttl = max(self.ttl_min_s, self.ttl_beta * ctx / PREFILL_TOK_S)
        self.stats["ttl_set"] += 1
        sched._spawn(self._expire(req.task_id, self.gen.get(req.task_id, 0), ttl, sched))

    async def _expire(self, tid: str, gen: int, ttl: float, sched: Scheduler) -> None:
        await asyncio.sleep(ttl)
        if self.gen.get(tid, 0) != gen or tid not in sched.task_slot or tid in self.releasing:
            return  # the tool call ended in time (or the task finished)
        if self._release(tid, sched):
            self.stats["ttl_releases"] += 1
            sched._pump()
        else:
            self.stats["ttl_expired_late"] += 1

    # ---- release / eviction ----
    def _release(self, tid: str, sched: Scheduler) -> bool:
        def then() -> None:
            self.releasing.discard(tid)
            if self.usage and tid in sched.task_slot and tid in sched.task_res:
                sched.set_reservation(tid, 0)  # KV is gone; the next request re-reserves from 0

        self.releasing.add(tid)
        if not sched.release_task_kv(tid, unpin=self.dynamic_slots, then=then):
            self.releasing.discard(tid)
            return False
        return True

    def after_pump(self, sched: Scheduler) -> None:
        """P1 deadlock breaker: nothing running or erasing, and every waiting request needs more pool."""
        if not self.usage or not sched.ready or self.releasing or any(s.busy for s in sched.slots):
            return
        if not all(not self._growth_fits(r, sched) for r in sched.ready):
            return
        oldest = min(sched.ready, key=lambda r: self.info[r.task_id]["seq"]).task_id
        holders = [t for t, n in sched.task_res.items()   # tasks that already sent their last step free
                   if n > 0 and t != oldest and t in sched.task_slot and t not in self.releasing  # soon
                   and self.gen.get(t, 0) < self.info[t]["steps"]]
        if not holders:
            return
        victim = max(holders, key=lambda t: self.info[t]["seq"])
        if self._release(victim, sched):
            self.stats["evictions"] += 1

    def on_task_done(self, task_id: str, sched: Scheduler) -> None:
        self.releasing.discard(task_id)

    def describe(self) -> dict:
        self.stats["growth_blocked_requests"] = len(self._blocked_reqs)
        return {"name": self.name, "reservation": "usage (prompt + n_predict, grows per step)" if self.usage
                else "peak_ctx_tokens", "ttl_beta": self.ttl_beta, "prefill_tok_s": PREFILL_TOK_S,
                "headroom": self.headroom if self.usage else None,
                "slots": "claimed on placement, released on TTL" if self.dynamic_slots else "pinned at admission",
                "stats": dict(self.stats)}
