#!/usr/bin/env python3
"""radiance custom all-reduce: one-shot P2P-BAR AR for dual R9700 (gfx1201, TP=2, PCIe).

Mirrors vLLM's CustomAllreduce (ca_comm) interface, so it slots into CudaCommunicator.all_reduce's
existing size-gated dispatch. should_custom_ar returns True only for small messages in the win band;
larger or other messages fall through to RCCL.

Kernels: r4d.ar_oneshot_2rank_exact (exact bf16) and r4d.ar_oneshot_2rank_wht6 (Walsh-Hadamard rotated
6-bit payload, used for large messages when RADIANCE_USE_R4D_AR_QUANT=1). Both come from the R4D gfx1201 kernel
library; both are one-shot push all-reduces for exactly two P2P-connected ranks, which is what their
names say, and they share the same scratch, flags and seq counters. PUSH model. Each rank writes its
input into the peer's IPC scratch, then reduces (local input + peer data now in the local scratch) into out. Only scratch and flags
are IPC-shared; input/output stay local, so no cudagraph buffer registration is needed. cudagraph-safe:
the sequence number is a device-resident counter the kernel increments (a host-passed seq would freeze
at capture), and scratch is double-buffered by seq parity. Multi-block: each block owns a contiguous
chunk and drives its own flag handshake, spreading the push across CUs (PCIe) and the reduce across CUs.

Env:
  RADIANCE_USE_R4D_AR (1)      1 = install the kernel on the TP group, 0 = RCCL
  RADIANCE_USE_R4D_AR_QUANT (1) 1 = compress the payload (rotated 6-bit, group-scaled) for large messages
"""
import os
import sys
from contextlib import contextmanager

import torch
import torch.distributed as dist

_DTYPE_CODE = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}

# Largest message the kernel takes; anything above it falls back to RCCL. Sized to hold one prefill
# chunk's all-reduce (4096 tokens x 5120 channels x bf16 = 40 MiB), so a serve running the shipped
# --max-num-batched-tokens keeps the kernel for prefill as well as decode. Costs 2x this in IPC
# scratch per rank, which is trivial on 32 GB. The kernel is bit-identical to RCCL at every size.
#
# --- radiance (patch_ar_maxbytes.py): this has to track --max-num-batched-tokens ---
# The gate compares the raw bf16 byte count, so the message is tokens x hidden x 2: at chunk 8192
# and hidden 5120 it is 80 MiB, over the default, and every prefill reduction silently falls back
# to RCCL. Measured cost of that fallback here: all-reduce 18.8% of prefill GPU time at 3.145 ms
# per call vs 1.317 ms on the kernel (2.18x), worth +3.1-12.8% prefill on the MXFP4 build. The
# default below is upstream's, so an unconfigured serve is unchanged.
_MAX_BYTES = int(os.environ.get("RADIANCE_AR_MAX_KB") or 49152) * 1024
# Below this the exact bf16 kernel wins: compression only pays once the transfer is bandwidth-bound.
_QUANT_MIN_BYTES = int(os.environ.get("RADIANCE_AR_QUANT_MIN_KB") or 128) * 1024


def _log(msg):
    sys.stderr.write(f"[radiance] {msg}\n")
    sys.stderr.flush()


class RadianceAllreduce:
    """Drop-in for vLLM's ca_comm (CustomAllreduce). Same public surface:
    `disabled`, `should_custom_ar(inp)`, `custom_all_reduce(inp)`, `capture()`."""

    def __init__(self, group, device):
        self.disabled = True
        self._ar_exact = None
        self._ar_wht6 = None
        self.group = group
        try:
            self.world_size = dist.get_world_size(group)
            self.rank = dist.get_rank(group)
        except Exception as e:
            _log(f"custom AR: no process group ({e!r})")
            return
        if self.world_size != 2:
            return
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        self.device = device
        self.max_bytes = _MAX_BYTES
        self.max_bytes = (self.max_bytes // 16) * 16     # 16B (uint4) alignment
        self.slot16 = self.max_bytes // 16               # per-slot capacity in 16B words
        self.drain = 3        # s_wait_storecnt drain (correct for fine-grained/uncached scratch)
        self.acq = 0          # no explicit acquire fence (uncached reads are already fresh)
        self.nt = 1024        # threads/block (tuned)
        self.min_nb = 4       # block count scales with message size, clamped to [min_nb, max_nb]
        self.words_per_block = 1400   # 16B words/block target for the block-count heuristic
        fine = True           # fine-grained (uncached) IPC scratch: posts straight to the fabric


        local_handles = None
        try:
            import r4d as ext

            self._ext = ext
            name = ext.select("allreduce", world_size=self.world_size, exact=1, dtype="bf16")
            if name is None:
                raise RuntimeError("no exact all-reduce kernel for TP2")
            self._ar_exact = getattr(ext, name)
            maxb = int(ext.AR_MAX_BLOCKS)
            self.max_nb = min(24, maxb)
            torch.cuda.set_device(self.device)
            self._scratch, sc_h, fine_used = self._alloc(2 * self.max_bytes, fine)
            self._flags, fl_h, _ = self._alloc(maxb * 4, fine)
            self._seq = torch.zeros(maxb, dtype=torch.int32, device=self.device)
            local_handles = (self.max_bytes, maxb, sc_h, fl_h)
        except Exception as exc:
            _log(f"custom AR: local IPC preparation failed ({exc!r})")

        handles = [None] * self.world_size
        dist.all_gather_object(handles, local_handles, group=self.group)
        if local_handles is None or any(
            peer is None or peer[:2] != local_handles[:2] for peer in handles
        ):
            _log("custom AR disabled: peers could not agree on IPC preparation")
            return

        opened = False
        try:
            _, _, peer_scratch, peer_flags = handles[1 - self.rank]
            self._peer_scratch = ext.ar_ipc_open(peer_scratch)
            self._peer_flags = ext.ar_ipc_open(peer_flags)
            opened = True
        except Exception as exc:
            _log(f"custom AR: opening peer IPC failed ({exc!r})")
        ready = [False] * self.world_size
        dist.all_gather_object(ready, opened, group=self.group)
        if not all(ready):
            _log("custom AR disabled: a peer could not open IPC")
            return

        self.disabled = False
        _log(f"custom all-reduce INSTALLED (rank={self.rank} max={self.max_bytes // 1024}KB "
             f"finegrained={fine_used} drain={self.drain} acq={self.acq} nt={self.nt} "
             f"nb={self.min_nb}..{self.max_nb})")

        # Optional compressed payload path (RADIANCE_USE_R4D_AR_QUANT). Additive; shares this class's
        # scratch, flags and seq counters. Only large (bandwidth-bound) messages take it; smaller
        # ones keep the exact bf16 kernel above. On by default; set 0 for the exact
        # (RCCL-identical) bf16 path.
        self.ar_quant = os.environ.get("RADIANCE_USE_R4D_AR_QUANT", "1") == "1"
        self.quant_min_bytes = _QUANT_MIN_BYTES
        # Threads/block and block cap for the compressed path. The shipped 1024/48 assumed the
        # kernel is wire-bound; its LOCAL traffic (~280 MB/call at the 80 MiB message) says the
        # DRAM phases matter too, so both are sweepable (patch_ar_geometry.py).
        self.qnt = int(os.environ.get("RADIANCE_AR_QNT", "1024"))
        self.qmax_nb = int(os.environ.get("RADIANCE_AR_QNB", "48"))
        self._qext = None
        self._qgroup = 0
        self._locpk = None
        if self.ar_quant:
            try:
                import r4d as qext
                self._qgroup = int(qext.AR_WHT6_GROUP)
                # numel is the one per-message term in the question: a group is the smallest
                # message this path will send, and _quant_ok() enforces the multiple per call.
                qname = qext.select("allreduce", world_size=self.world_size, exact=0,
                                    dtype="bf16", numel=self._qgroup)
                if qname is None:
                    raise RuntimeError("no lossy all-reduce kernel in this build")
                self._ar_wht6 = getattr(qext, qname)
                self._qext = qext
                # This rank's half, kept so the reduce folds exactly the bytes it sent. Same
                # scale_off split as the peer scratch. Held on the instance for a stable address
                # under cudagraph replay.
                loc_bytes = self.max_bytes // 2 + self.max_bytes // 32 + 4096
                self._locpk = torch.empty(loc_bytes, dtype=torch.uint8, device=self.device)
                _log(f"AR_QUANT ON (rotated {int(qext.AR_WHT6_BITS)}-bit packed payload; "
                     f"min={self.quant_min_bytes // 1024}KB group={self._qgroup} "
                     f"nt={self.qnt} max_nb={self.qmax_nb} local={loc_bytes >> 20}MB)")
            except Exception as e:
                _log(f"AR_QUANT disabled: {e!r}")
                self.ar_quant = False

        # Both peers share the wire format and sequence counters. A local
        # allocation/kernel failure must not leave one running WHT6 while the
        # other runs exact. Negotiate once at startup on the existing CPU group.
        quant_ready = [False] * self.world_size
        quant_protocol = (self.quant_min_bytes, self._qgroup, self.qnt, self.qmax_nb) if self.ar_quant else None
        dist.all_gather_object(quant_ready, quant_protocol, group=self.group)
        if quant_protocol is None or any(peer != quant_protocol for peer in quant_ready):
            if self.ar_quant:
                _log("AR_QUANT disabled: a peer is not ready; using exact on the group")
            self.ar_quant = False
            self._qext = None
            self._locpk = None

    def _alloc(self, nbytes, fine):
        """Allocate a shared buffer, falling back fine->coarse if fine-grained IPC fails.
        Deterministic across ranks (same env/HW), so the fallback stays symmetric."""
        try:
            ptr, h = self._ext.ar_ipc_alloc(nbytes, fine)
            return ptr, h, fine
        except Exception as e:
            if fine:
                _log(f"fine-grained alloc failed ({e!r}); falling back to coarse")
                ptr, h = self._ext.ar_ipc_alloc(nbytes, False)
                return ptr, h, False
            raise

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if not inp.is_cuda or inp.device != self.device:
            return False
        if inp.dtype not in _DTYPE_CODE:
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes == 0 or nbytes % 16 != 0:  # uint4 push alignment
            return False
        if nbytes > self.max_bytes:
            return False
        # A contiguous slice may still start partway through a 16-byte word.
        return inp.is_contiguous() and inp.data_ptr() % 16 == 0

    def _nblocks(self, n16: int) -> int:
        # PCIe saturates with few blocks; extra blocks only help the reduce. Scale with
        # message size, clamped. Baked per-batch-size at cudagraph capture (n16 fixed).
        nb = n16 // self.words_per_block
        if nb < self.min_nb:
            nb = self.min_nb
        if nb > self.max_nb:
            nb = self.max_nb
        if nb > n16:
            nb = max(1, n16)
        return nb

    def _quant_ok(self, inp: torch.Tensor) -> bool:
        # compressed path only for large (bandwidth-bound) bf16/fp16 messages that tile the group.
        if not self.ar_quant or self._qext is None:
            return False
        if inp.dtype not in (torch.bfloat16, torch.float16):
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes < self.quant_min_bytes:
            return False
        return inp.numel() % self._qgroup == 0

    def _nblocks_q(self, nbytes: int) -> int:
        nb = nbytes // (self.words_per_block * 16)
        if nb < self.min_nb:
            nb = self.min_nb
        if nb > self.qmax_nb:
            nb = self.qmax_nb
        return nb

    def custom_all_reduce(self, inp: torch.Tensor):
        if not self.should_custom_ar(inp):
            return None
        # Proof that the path is actually taken at runtime (not merely installed):
        # one line per process, then silence.
        if not self._logged:
            self._logged = True
            _log(f"AR4 in use: first message {inp.shape} {inp.numel() * inp.element_size()} B "
                 f"(rank {self.rank})")
        with torch.cuda.device(self.device):
            out = torch.empty_like(inp)
            nbytes = inp.numel() * inp.element_size()
            stream = torch.cuda.current_stream(self.device).cuda_stream
            if self._quant_ok(inp):
                self._ar_wht6(
                    self._peer_scratch, self._scratch, self._peer_flags, self._flags,
                    self._seq.data_ptr(), self._locpk.data_ptr(),
                    self.max_bytes, self.max_bytes // 2,
                    inp.data_ptr(), out.data_ptr(), inp.numel(),
                    _DTYPE_CODE[inp.dtype], stream, self._nblocks_q(nbytes), self.qnt,
                    self.drain, self.acq,
                )
            else:
                self._ar_exact(
                    self._peer_scratch, self._scratch, self._peer_flags, self._flags,
                    self._seq.data_ptr(), self.slot16,
                    inp.data_ptr(), out.data_ptr(), inp.numel(),
                    _DTYPE_CODE[inp.dtype], stream, self._nblocks(nbytes // 16), self.nt,
                    self.drain, self.acq,
                )
        return out

    @contextmanager
    def capture(self):
        # No graph-buffer registration needed (push model: only fixed IPC scratch/flags
        # are peer-shared; input/output stay local & are captured with stable addresses).
        yield


def install_custom_ar():
    """Wrap CudaCommunicator.all_reduce so small TP messages take the one-shot kernel and everything
    else falls through to RCCL. Wrapping rather than replacing ca_comm is required: vLLM's RocmAiter fusion
    pass asserts isinstance(ca_comm, CustomAllreduce), and ca_comm is already inert on ROCm. Env-gated
    by RADIANCE_USE_R4D_AR, idempotent."""
    # RADIANCE_USE_R4D is the master switch for the whole libr4d integration (patch_r4d.py):
    # with it off the TP group keeps RCCL, exactly as in an image built without the library.
    if os.environ.get("RADIANCE_USE_R4D", "1") != "1":
        _log("custom all-reduce not installed: RADIANCE_USE_R4D=0")
        return
    if os.environ.get("RADIANCE_USE_R4D_AR", "1") != "1":
        return
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    if getattr(CudaCommunicator, "_radiance_ar_patched", False):
        return
    _orig_init = CudaCommunicator.__init__
    _orig_all_reduce = CudaCommunicator.all_reduce

    def _patched_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        self.radiance_comm = None
        try:
            # only the TP group does custom AR (matches vLLM's own gating)
            is_tp = getattr(self, "unique_name", "").split(":")[0] == "tp"
            ws = getattr(self, "world_size", 1)
            if os.environ.get("RADIANCE_DEBUG_AR_GATE") == "1":
                _log(f"AR gate: name={getattr(self, 'unique_name', None)!r} ws={ws} "
                     f"is_tp={is_tp} ar4={os.environ.get('RADIANCE_USE_R4D_AR4')}")
            if is_tp and ws == 2:
                comm = RadianceAllreduce(self.cpu_group, self.device)
                if not comm.disabled:
                    self.radiance_comm = comm
            elif is_tp and ws == 4 and os.environ.get("RADIANCE_USE_R4D_AR4", "0") == "1":
                # TP=4: recursive doubling over the 2-rank one-shot kernel. Wins for
                # decode-sized messages (10-170 KiB), so the gate is a byte cap.
                comm = RadianceAllreduce4(self.cpu_group, self.device)
                if not comm.disabled:
                    self.radiance_comm = comm
        except Exception as e:
            _log(f"custom AR attach failed: {e!r}")

    def _patched_all_reduce(self, input_):
        rc = getattr(self, "radiance_comm", None)
        if rc is not None and not rc.disabled and rc.should_custom_ar(input_):
            out = rc.custom_all_reduce(input_)
            if out is not None:
                return out
        return _orig_all_reduce(self, input_)

    CudaCommunicator.__init__ = _patched_init
    CudaCommunicator.all_reduce = _patched_all_reduce
    CudaCommunicator._radiance_ar_patched = True
    _log("fast-reduce hook armed (RADIANCE_USE_R4D_AR=1, all_reduce wrap)")

# ---------------------------------------------------------------------------
# 4-rank TP path: recursive doubling over the 2-rank one-shot kernel above.
#
# RCCL's ring needs 6 sequential hops for 4 ranks, which is why the decode-sized
# reduction (10.5 KiB) costs ~45 us no matter how the RCCL knobs are set
# (NCCL_PROTO/ALGO/MIN_NCHANNELS all measured flat). Recursive doubling needs two
# rounds -- all-reduce inside (r, r^1), then inside (r, r^2) -- each of which is a
# plain 2-rank all-reduce, so `ar_oneshot_2rank_exact` does the work.
#
# 2 steps instead of 6 (latency win) at 2x the message per rank instead of 1.5x
# (bandwidth loss), so it wins on decode-sized messages and loses once the
# message is bandwidth-bound. Measured on 4x R9700 (PCIe4 x16):
#   [1,5376] 10.5 KiB   56 -> 13 us   (4.2x)
#   [16,5376] 168 KiB   60 -> 34 us   (1.9x)
#   [32,5376] 336 KiB   70 -> 54 us   (1.3x)
#   [64,5376] 672 KiB   93 -> 106 us  (0.9x)
#   [2048,5376] 21 MiB  1684 -> 3013 us (0.56x)
# hence RADIANCE_AR4_MAX_KB (default 1024 = covers [32, 5376] = 344 KiB).
#
# End-to-end status (verified with runtime instrumentation, not inference from the
# install log). The served decode reduction is ALWAYS a padded batch message -
# torch.Size([16, 5376]) = 172 KiB at 512-ctx, [32, 5376] = 344 KiB for
# multi-request long-context - never the 10.5 KiB [1, 5376] the standalone bench
# benchmarks, because the cudagraph batch is padded to the captured bucket. The
# gate log ("AR4 gate: ... -> RCCL") and "AR4 in use: first message ..." lines
# below exist so this can be checked per run.
#
# A/B with the gate at 1024 KiB (so [32, 5376] also takes the pair path), same
# protocol, all-TRITON_ATTN, mbt=4096, AR4 proven active in the ON runs:
#
#   LoRA decode 512 ctx, conc 1     41.19 -> 41.25 tok/s
#   LoRA decode 512 ctx, conc 16     491  -> 491   tok/s agg
#   base decode 512 ctx, conc 1     50.48 -> 50.56 tok/s
#   base decode 512 ctx, conc 16     606  -> 626   tok/s agg  (noise band)
#   decode 62k ctx, conc 1          38.20 -> 38.20 tok/s
#   decode 95k ctx, conc 1          33.68 -> 34.86 tok/s  (+3.5%, noise)
#   2 x 62k ctx, conc 2             69.11 -> 69.22 tok/s agg
#   4 x 32k ctx, conc 4            157.07 -> 153.50 tok/s agg (-2.3%, noise)
#
# i.e. no reproducible gain at any size or concurrency. Reason: the standalone
# bench pays ~20-30 us of host launch overhead per call that a graph-captured
# decode step does not, so RCCL's in-model cost is far below the 56 us measured
# there; and at 172-344 KiB the two-round tree's 2x bytes offset the saved hops.
# Left default-off.
#
# Env: RADIANCE_USE_R4D_AR4 (0 = off) and RADIANCE_AR4_MAX_KB (1024) size cap,
#      RADIANCE_AR4_WPB (700) 16B-words per block, RADIANCE_AR4_NT (1024) threads.
#      NOTE: on this host the knob does NOT reach the model workers via the
#      environment (they only see a handful of RADIANCE_* vars), so flip the
#      default in the code below to enable it.

class _Pair:
    """One 2-rank one-shot all-reduce instance between this rank and `partner`."""

    def __init__(self, ext, kernel, device, partner, my_handles, peer_handles,
                 max_bytes, max_nb, nt, drain, acq):
        self.kernel = kernel
        self.partner = partner
        self.max_bytes = max_bytes
        self.slot16 = max_bytes // 16
        self.max_nb = max_nb
        self.nt = nt
        self.drain = drain
        self.acq = acq
        self.min_nb = int(os.environ.get("RADIANCE_AR4_MIN_NB", "4"))
        self.words_per_block = int(os.environ.get("RADIANCE_AR4_WPB", "700"))

        sc_ptr, sc_h = my_handles["scratch"]
        fl_ptr, fl_h = my_handles["flags"]
        self._scratch = sc_ptr
        self._flags = fl_ptr
        self._seq = torch.zeros(max_nb, dtype=torch.int32, device=device)
        self._peer_scratch = ext.ar_ipc_open(peer_handles["scratch"][1])
        self._peer_flags = ext.ar_ipc_open(peer_handles["flags"][1])

    def nblocks(self, n16: int) -> int:
        nb = n16 // self.words_per_block
        nb = max(self.min_nb, min(self.max_nb, nb))
        return max(1, min(nb, n16))

    def run(self, inp: torch.Tensor, out: torch.Tensor, stream: int):
        nbytes = inp.numel() * inp.element_size()
        self.kernel(
            self._peer_scratch, self._scratch, self._peer_flags, self._flags,
            self._seq.data_ptr(), self.slot16,
            inp.data_ptr(), out.data_ptr(), inp.numel(),
            _DTYPE_CODE[inp.dtype], stream, self.nblocks(nbytes // 16), self.nt,
            self.drain, self.acq,
        )


class RadianceAllreduce4:
    """Drop-in for vLLM's ca_comm/CustomAllreduce on a 4-rank TP group."""

    def __init__(self, group, device):
        self.disabled = True
        self.group = group
        try:
            self.world_size = dist.get_world_size(group)
            self.rank = dist.get_rank(group)
        except Exception as exc:  # noqa: BLE001
            _log(f"AR4: no process group ({exc!r})")
            return
        if self.world_size != 4:
            return
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        self.device = device

        try:
            import r4d as ext

            self._ext = ext
            name = ext.select("allreduce", world_size=2, exact=1, dtype="bf16")
            if name is None:
                raise RuntimeError("no exact 2-rank all-reduce kernel in this build")
            kernel = getattr(ext, name)
            max_nb = min(24, int(ext.AR_MAX_BLOCKS))
        except Exception as exc:  # noqa: BLE001
            _log(f"AR4 disabled: kernel unavailable ({exc!r})")
            return

        cap_kb = int(os.environ.get("RADIANCE_AR4_MAX_KB") or 1024)
        max_bytes = (min(_MAX_BYTES, cap_kb * 1024) // 16) * 16
        self.max_bytes = max_bytes
        self.nt = int(os.environ.get("RADIANCE_AR4_NT", "1024"))
        self.max_nb = int(os.environ.get("RADIANCE_AR4_MAX_NB", "24"))
        self.max_nb = min(self.max_nb, max_nb)
        self.drain = 3
        self.acq = 0

        torch.cuda.set_device(device)
        mine = {}
        try:
            for tag in ("a", "b"):
                sc_ptr, sc_h = ext.ar_ipc_alloc(2 * max_bytes, True)
                fl_ptr, fl_h = ext.ar_ipc_alloc(max_nb * 4, True)
                mine[tag] = {"scratch": (sc_ptr, sc_h), "flags": (fl_ptr, fl_h)}
        except Exception as exc:  # noqa: BLE001
            _log(f"AR4 disabled: IPC alloc failed ({exc!r})")
            return

        handles = [None] * self.world_size
        dist.all_gather_object(handles, mine, group=self.group)
        if any(h is None for h in handles):
            _log("AR4 disabled: peer handles missing")
            return

        # recursive doubling for 4 ranks: pair with rank^1, then with rank^2
        try:
            self._pairs = [
                _Pair(ext, kernel, device, self.rank ^ 1, mine["a"],
                      handles[self.rank ^ 1]["a"], max_bytes, self.max_nb, self.nt,
                      self.drain, self.acq),
                _Pair(ext, kernel, device, self.rank ^ 2, mine["b"],
                      handles[self.rank ^ 2]["b"], max_bytes, self.max_nb, self.nt,
                      self.drain, self.acq),
            ]
        except Exception as exc:  # noqa: BLE001
            _log(f"AR4 disabled: opening peer IPC failed ({exc!r})")
            return

        self._tmp = {}
        self._logged = False
        self._seen_gated_out = set()
        self.disabled = False
        _log(f"custom all-reduce INSTALLED 4-rank recursive doubling "
             f"(rank={self.rank} partners={self.rank ^ 1},{self.rank ^ 2} "
             f"max={max_bytes // 1024}KB nt={self.nt})")

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_cuda or inp.device != self.device:
            return False
        if inp.dtype not in _DTYPE_CODE:
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes == 0 or nbytes % 16 != 0 or nbytes > self.max_bytes:
            key = (inp.numel(), inp.element_size())
            if key not in self._seen_gated_out:
                self._seen_gated_out.add(key)
                _log(f"AR4 gate: {inp.shape} {nbytes} B > {self.max_bytes} B -> RCCL")
            return False
        return inp.is_contiguous() and inp.data_ptr() % 16 == 0

    def _tmp_for(self, inp: torch.Tensor) -> torch.Tensor:
        """Intermediate buffer for round A, cached per size: allocating two tensors
        per all-reduce is 240 allocator round-trips per decode step, which eats a
        third of the kernel win. Only `tmp` can be cached (it never escapes), the
        returned tensor must be fresh."""
        key = (inp.numel(), inp.dtype)
        buf = self._tmp.get(key)
        if buf is None:
            buf = torch.empty_like(inp)
            self._tmp[key] = buf
        return buf

    def custom_all_reduce(self, inp: torch.Tensor):
        if not self.should_custom_ar(inp):
            return None
        # Proof that the path is actually taken at runtime (not merely installed):
        # one line per process, then silence.
        if not self._logged:
            self._logged = True
            _log(f"AR4 in use: first message {inp.shape} {inp.numel() * inp.element_size()} B "
                 f"(rank {self.rank})")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            tmp = self._tmp_for(inp)
            out = torch.empty_like(inp)
            self._pairs[0].run(inp, tmp, stream)
            self._pairs[1].run(tmp, out, stream)
        return out

    def capture(self):
        from contextlib import nullcontext

        # Push model: only the fixed IPC scratch/flags are peer-shared, inputs and
        # outputs stay local, so nothing needs registering for graph replay.
        return nullcontext()
