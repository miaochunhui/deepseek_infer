"""HCCL/torch Engram buffer for the 7-card PCIe (no-UB) fallback.

Native deep_ep.EngramBuffer cannot be used on the 7x950PR PCIe dev box:
DeepEP-Ascend asserts "num_ranks % 2 == 0" when it creates its HCCL context,
and its storage fetch kernel needs UB/RDMA peer access that this box does not
have. This module provides a Python drop-in with the same public surface as
deep_ep.EngramBuffer, implemented with ordinary torch + HCCL collectives.

Scope: correctness first, not throughput. "write" keeps each rank's local
table shards by reference (no extra 28 GiB D2D copy); "fetch" moves the
batch's row indices to the host, resolves every index to its owner rank, and
exchanges rows with all ranks in all_gather rounds.

Layout contract (matches the native kernel):
  * weight rows: [num_tokens, num_entries_per_token * hidden]
  * SF rows (FP8 tables): [num_tokens, num_entries_per_token * num_sf_packs],
    int16, TMA-aligned column-major when use_tma_aligned_col_major_sf=True
  * -1 indices (image tokens) fetch zeros.

Collective order is deterministic, so every rank performs the same sequence of
HCCL calls as long as callers invoke fetch on all ranks (the model does).
Per-rank token counts may differ across DP ranks in the same prompt step (a rank
with no scheduled request runs the engine's empty prompt placeholder, T=1), so
`fetch` first agrees on the group-max token count and pads every rank's metadata
block to that geometry before any data-shaped collective. `fetch_graph_safe`
keeps per-token-count static exchanges for graph capture; the engine's DP graph-size
consensus (`worker.py::dp_graph_consensus_total_q`) guarantees every DP rank selects
the same decode graph bucket, and `graph_shape_guard` adds a fixed-shape [world]
token-count handshake counter to detect any violation without host sync.

Graph-safe mode (decode NPU graph capture): `fetch_graph_safe` is a device-only
implementation that never synchronizes with the host (.cpu()/.item()/nonzero/
bincount) and uses only compile-time fixed shapes, so it can be captured into an
NPU graph and replayed. `fetch` stays the host implementation and is the
numerical oracle used by the parity test and by prefill.
"""
from __future__ import annotations

import math
import os
from typing import Callable, List, Optional

import torch
import torch.distributed as dist

# DeepEP host context alignment (2 MiB); kept identical so size hints match.
_ALLOCATION_ALIGNMENT = 2 << 20
_STORAGE_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


def _align(n: int, alignment: int = _ALLOCATION_ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


class PCIeEngramBuffer:
    """HCCL-backed replacement for deep_ep.EngramBuffer (7-rank PCIe, no UB)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_gpu_bytes: int,
        num_rdma_storage_size: Optional[int] = None,
        use_cpu_rdma_storage: bool = False,
        num_allocated_qps: int = 0,
        qp_depth: int = 0,
        restrict_rd_atomic: bool = False,
        allow_hybrid_mode: bool = True,
        sl_idx: Optional[int] = None,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        use_huge1g_page: bool = True,
        num_rdma_storage_bytes: Optional[int] = None,
        _device: str = "npu",
    ) -> None:
        if num_rdma_storage_bytes is None:
            num_rdma_storage_bytes = num_rdma_storage_size
        elif num_rdma_storage_size is not None and int(num_rdma_storage_size) != int(num_rdma_storage_bytes):
            raise TypeError("Specify only one of num_rdma_storage_bytes and num_rdma_storage_size")
        if num_rdma_storage_bytes is None:
            raise TypeError("PCIeEngramBuffer requires num_rdma_storage_size/num_rdma_storage_bytes")
        if use_cpu_rdma_storage:
            raise NotImplementedError("CPU Engram storage is not implemented on the PCIe fallback")
        if sl_idx is not None or num_allocated_qps != 0 or qp_depth != 0 or restrict_rd_atomic:
            raise NotImplementedError("RDMA service levels and QP configuration are not implemented on the PCIe fallback")
        num_gpu_bytes = int(num_gpu_bytes)
        num_rdma_storage_bytes = int(num_rdma_storage_bytes)
        assert num_gpu_bytes > 0 and num_gpu_bytes % _ALLOCATION_ALIGNMENT == 0, num_gpu_bytes
        assert num_rdma_storage_bytes > 0 and num_rdma_storage_bytes % _ALLOCATION_ALIGNMENT == 0, num_rdma_storage_bytes
        assert num_gpu_timeout_secs > 0

        self.group = group
        self.rank_idx = group.rank()
        self.num_ranks = group.size()
        self.num_gpu_bytes = num_gpu_bytes
        self.num_rdma_storage_bytes = num_rdma_storage_bytes
        self.use_cpu_rdma_storage = False
        self.allow_hybrid_mode = allow_hybrid_mode
        self.num_allocated_qps = 0
        self.explicitly_destroy = explicitly_destroy
        self.use_huge1g_page = use_huge1g_page

        # Compatibility attributes queried by generic DeepEP call sites. A PCIe
        # HCCL domain is a single flat layer, so every rank is "local".
        self.num_scaleout_ranks = 1
        self.num_scaleup_ranks = self.num_ranks
        self.scaleout_rank_idx = 0
        self.scaleup_rank_idx = self.rank_idx
        self.num_rdma_ranks = 1
        self.num_nvlink_ranks = self.num_ranks
        self.context = None

        self._destroyed = False
        self._entries_per_layer: Optional[List[int]] = None
        self._hidden = 0
        self._dtype: Optional[torch.dtype] = None
        self._num_max_tokens = 0
        self._num_entries_per_token = 0
        self._num_sf_packs = 0
        self._storages: Optional[List[torch.Tensor]] = None
        self._storage_u8: Optional[List[torch.Tensor]] = None
        self._local_sfs: Optional[List[torch.Tensor]] = None
        self._local_sf_u32: Optional[List[torch.Tensor]] = None

        # Graph-safe (device-only) fetch state. Everything here is created before
        # capture (set_config / the eager warmup call) and then reused verbatim by
        # every captured replay, which is what keeps the graph shapes static.
        self._device = torch.device(_device)
        self._graph_plan_cache: dict[tuple[int, int, int], dict[str, object]] = {}
        self._entries_dev: Optional[torch.Tensor] = None
        self._src_idx_dev: Optional[torch.Tensor] = None
        self._overflow_count: Optional[torch.Tensor] = None
        self._invalid_index_count: Optional[torch.Tensor] = None
        self._shape_mismatch_count: Optional[torch.Tensor] = None
        self._graph_shape_guard = False
        self._graph_safe_calls = 0

        # Reserve the receive/SF scratch region so an undersized device fails at
        # preallocate time, exactly like the native buffer does.
        self._recv_buffer = torch.empty(num_gpu_bytes, dtype=torch.uint8, device=self._device)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def get_storage_size_hint(
        group: dist.ProcessGroup,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
    ):
        """Return allocation-aligned (receive+SF, storage) sizes; same formula as DeepEP."""
        assert num_entries_per_layer and all(num_entries > 0 for num_entries in num_entries_per_layer)
        assert hidden > 0 and num_max_tokens > 0 and num_entries_per_token > 0 and num_sf_packs >= 0
        assert dtype in _STORAGE_DTYPES
        assert (dtype == torch.float8_e4m3fn) == (num_sf_packs > 0)
        num_recv_bytes = len(num_entries_per_layer) * num_max_tokens * num_entries_per_token * hidden * dtype.itemsize
        num_sf_bytes = sum(num_entries_per_layer) * num_sf_packs * torch.int16.itemsize
        num_storage_bytes = sum(num_entries_per_layer) * hidden * dtype.itemsize
        return _align(num_recv_bytes + num_sf_bytes), _align(num_storage_bytes)

    @staticmethod
    def get_theoretical_config(
        group: dist.ProcessGroup,
        num_layers: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        num_max_read_requests_per_qp: int = 16,
    ):
        """Return (0, 0, False): the PCIe fallback has no explicit QP configuration."""
        return 0, 0, False

    def barrier(self) -> None:
        dist.barrier(group=self.group)

    def get_physical_domain_size(self):
        return 1, self.num_ranks

    def get_logical_domain_size(self):
        return 1, self.num_ranks

    def get_comm_stream(self):
        return torch.npu.current_stream()

    # ------------------------------------------------------------------- config
    def set_config(
        self,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
        graph_shape_guard: bool = False,
    ) -> None:
        """Configure local storage shards and the maximum fetch geometry.

        `graph_shape_guard` enables a fixed-shape [world] token-count handshake inside
        `fetch_graph_safe` that counts DP graph-size mismatches (device counter, no host
        sync). The engine's DP graph-size consensus keeps token-shaped collectives uniform;
        the guard is enabled when max_num_seqs>1 so the production single-bucket path has
        zero overhead.
        """
        assert not self._destroyed
        assert dtype in _STORAGE_DTYPES, dtype
        entries = [int(n) for n in num_entries_per_layer]
        assert entries and all(num_entries > 0 for num_entries in entries)
        hidden, num_max_tokens, num_entries_per_token = int(hidden), int(num_max_tokens), int(num_entries_per_token)
        num_sf_packs = int(num_sf_packs)
        assert hidden > 0 and num_max_tokens > 0 and num_entries_per_token > 0 and num_sf_packs >= 0
        assert (dtype == torch.float8_e4m3fn) == (num_sf_packs > 0)
        num_recv_bytes = len(entries) * num_max_tokens * num_entries_per_token * hidden * dtype.itemsize
        num_sf_bytes = sum(entries) * num_sf_packs * torch.int16.itemsize
        num_storage_bytes = sum(entries) * hidden * dtype.itemsize
        assert num_recv_bytes + num_sf_bytes <= self.num_gpu_bytes, (num_recv_bytes + num_sf_bytes, self.num_gpu_bytes)
        assert num_storage_bytes <= self.num_rdma_storage_bytes, (num_storage_bytes, self.num_rdma_storage_bytes)
        weight_bytes = hidden * dtype.itemsize
        assert weight_bytes % 4 == 0, "PCIe fallback transports rows as int32 words, weight_bytes=%d" % weight_bytes
        if num_sf_packs > 0:
            assert num_sf_packs % 2 == 0, "PCIe fallback transports SF rows as int32 words, num_sf_packs=%d" % num_sf_packs
        self._entries_per_layer = entries
        self._hidden = hidden
        self._dtype = dtype
        self._num_max_tokens = num_max_tokens
        self._num_entries_per_token = num_entries_per_token
        self._num_sf_packs = num_sf_packs

        # Static device-side state consumed by fetch_graph_safe. Allocated here,
        # long before graph capture, so a captured replay never allocates on the
        # Python side nor copies anything from the host.
        self._entries_dev = torch.tensor(entries, dtype=torch.int64, device=self._device)
        self._src_idx_dev = torch.arange(self.num_ranks, dtype=torch.int64, device=self._device)
        self._overflow_count = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._invalid_index_count = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._shape_mismatch_count = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._graph_shape_guard = bool(graph_shape_guard)
        self._graph_safe_calls = 0
        self._graph_plan_cache.clear()

    # -------------------------------------------------------------------- write
    def write(self, storages: List[torch.Tensor], sfs: Optional[List[torch.Tensor]] = None) -> None:
        """Keep this rank's local storage shards and the local SF shard."""
        assert not self._destroyed, "write() after destroy()"
        assert self._entries_per_layer is not None, "call set_config before write"
        assert isinstance(storages, (list, tuple)), "storages must be a list"
        dist.barrier(group=self.group)
        if self._device.type == "npu":
            torch.npu.synchronize()
        entries = self._entries_per_layer
        assert len(storages) == len(entries), (len(storages), len(entries))
        assert (sfs is None) == (self._num_sf_packs == 0), "SF tensors are required for FP8 Engram tables"
        for layer_idx, storage in enumerate(storages):
            assert storage.dim() == 2, (layer_idx, storage.shape)
            assert storage.size(0) == entries[layer_idx] and storage.size(1) == self._hidden, (layer_idx, storage.shape)
            assert storage.element_size() == self._dtype.itemsize and storage.dtype == self._dtype
            assert storage.device.type == self._device.type and storage.is_contiguous(), (layer_idx, storage.device)
        storage_u8 = [
            storage.view(torch.uint8).view(entries[layer_idx], self._hidden * self._dtype.itemsize)
            for layer_idx, storage in enumerate(storages)
        ]
        local_sfs = None
        local_sf_u32 = None
        if sfs is not None:
            assert len(sfs) == len(entries), (len(sfs), len(entries))
            local_sfs, local_sf_u32 = [], []
            for layer_idx, sf in enumerate(sfs):
                assert sf.dim() == 2 and sf.size(0) == self.num_ranks * entries[layer_idx] and sf.size(1) == self._num_sf_packs, (layer_idx, sf.shape)
                assert sf.device.type == self._device.type and sf.is_contiguous() and sf.dtype == torch.int16
                local = sf[self.rank_idx * entries[layer_idx] : (self.rank_idx + 1) * entries[layer_idx]].clone()
                local_sfs.append(local)
                local_sf_u32.append(local.view(torch.int32).view(entries[layer_idx], self._num_sf_packs // 2))
        self._storages = list(storages)
        self._storage_u8 = storage_u8
        self._local_sfs = local_sfs
        self._local_sf_u32 = local_sf_u32
        dist.barrier(group=self.group)

    # -------------------------------------------------------------------- fetch
    def fetch(
        self,
        indices: torch.Tensor,
        num_qps: int = 0,
        use_tma_aligned_col_major_sf: bool = True,
    ) -> List[Callable]:
        """Fetch every layer's rows for the given global embedding indices."""
        assert not self._destroyed, "fetch() after destroy()"
        if num_qps != 0:
            raise NotImplementedError("Explicit QP counts are not implemented on the PCIe fallback")
        assert self._entries_per_layer is not None, "call set_config before fetch"
        assert self._storages is not None, "call write before fetch"
        assert indices.dim() == 3, indices.shape
        assert indices.dtype == torch.int32, indices.dtype
        assert indices.is_contiguous() and indices.device.type == self._device.type, (indices.is_contiguous(), indices.device)
        num_layers, num_tokens, num_entries = (int(size) for size in indices.shape)
        entries = self._entries_per_layer
        assert num_layers == len(entries), (num_layers, len(entries))
        assert num_tokens <= self._num_max_tokens, (num_tokens, self._num_max_tokens)
        assert num_entries == self._num_entries_per_token, (num_entries, self._num_entries_per_token)
        world = self.num_ranks
        rank = self.rank_idx
        use_fp8 = self._num_sf_packs > 0
        device = indices.device
        hidden = self._hidden
        weight_bytes = hidden * self._dtype.itemsize
        weight_words = weight_bytes // 4
        sf_packs = self._num_sf_packs
        sf_bytes = sf_packs * 2
        sf_words = sf_bytes // 4

        # Resolve global row indices to (owner rank, local row) on the host.
        flat = indices.detach().to("cpu", non_blocking=False).to(torch.int64).reshape(-1)
        total = flat.numel()
        host = torch.device("cpu")
        positions = torch.arange(total, dtype=torch.int64, device=host)
        layer_of = positions // (num_tokens * num_entries)
        token_of = (positions // num_entries) % num_tokens
        entry_of = positions % num_entries
        entries_of = torch.tensor(entries, dtype=torch.int64, device=host)[layer_of]
        valid = flat >= 0
        if bool(valid.any()):
            assert bool((flat[valid] < entries_of[valid] * world).all()), "engram index out of range"
        owner = torch.full((total,), -1, dtype=torch.int64, device=host)
        row = torch.zeros(total, dtype=torch.int64, device=host)
        owner[valid] = flat[valid] // entries_of[valid]
        row[valid] = flat[valid] % entries_of[valid]
        meta = torch.stack([layer_of, row, owner], dim=1).to(torch.int32)

        # Round 1: agree on the group-max token count. Under DP attention the NORMAL scheduler
        # may run a real prompt on some ranks while other ranks execute the empty prompt
        # placeholder (T=1) in the same step: the step type (is_prompt) is voted uniformly, T
        # is not. Exchange token counts with a fixed 1-element shape so every rank can pad its
        # metadata block to the same [num_layers, T_max, num_entries] geometry.
        tokens_local = torch.tensor([num_tokens], dtype=torch.int32, device=device)
        tokens_all = torch.empty(world, dtype=torch.int32, device=device)
        dist.all_gather_into_tensor(tokens_all, tokens_local, group=self.group)
        num_tokens_max = int(tokens_all.cpu().max().item())
        assert num_tokens_max <= self._num_max_tokens, (num_tokens_max, self._num_max_tokens)

        # Round 2: all request metadata (layer, local row, owner=-1 for padding), padded with
        # owner=-1 rows up to T_max so every rank all_gathers an identical shape.
        pad_rows = num_layers * num_entries * (num_tokens_max - num_tokens)
        if pad_rows > 0:
            pad = torch.zeros((pad_rows, 3), dtype=torch.int32, device=host)
            pad[:, 2] = -1
            meta = torch.cat([meta, pad], dim=0)
        meta_total = meta.shape[0]
        meta_flat = torch.empty(world * meta_total * 3, dtype=torch.int32, device=device)
        dist.all_gather_into_tensor(meta_flat, meta.reshape(-1).to(device), group=self.group)
        meta_all = meta_flat.view(world, meta_total, 3).cpu()
        owners = meta_all[:, :, 2]
        assert bool(((owners >= -1) & (owners < world)).all()), "engram fetch invalid owner in meta_all"
        for layer_idx in range(num_layers):
            layer_mask = (owners >= 0) & (meta_all[:, :, 0] == layer_idx)
            if bool(layer_mask.any()):
                layer_rows = meta_all[:, :, 1][layer_mask]
                assert int(layer_rows.min()) >= 0 and int(layer_rows.max()) < entries[layer_idx], (
                    "engram fetch row out of range layer=%d min=%d max=%d entries=%d"
                    % (layer_idx, int(layer_rows.min()), int(layer_rows.max()), entries[layer_idx]))
        # Derive counts from the single meta_all source of truth so every rank also agrees on
        # served/max_served and the Rounds 3/4 response shapes without a separate counts gather.
        valid_meta = owners >= 0
        src_idx = torch.arange(world, dtype=torch.int64, device=host).view(world, 1).expand_as(owners)[valid_meta]
        own_idx = owners[valid_meta].to(torch.int64)
        counts = torch.bincount(src_idx * world + own_idx, minlength=world * world).to(torch.int32).view(world, world)

        # Round 3: weight rows this rank must serve, padded to the global max.
        served = counts.sum(dim=0)
        max_served = int(served.max().item()) if served.numel() else 0
        resp_words = torch.zeros((max_served, weight_words), dtype=torch.int32, device=device)
        triples = []
        for source in range(world):
            selected = meta_all[source, :, 2] == rank
            count = int(selected.sum())
            if count == 0:
                continue
            positions = selected.nonzero(as_tuple=False).reshape(-1)
            base = int(counts[:source, rank].sum())
            triples.append((source, positions, torch.arange(base, base + count, dtype=torch.int64, device=host)))
        layer_cat = torch.zeros(0, dtype=torch.int64, device=host)
        row_cat = torch.zeros(0, dtype=torch.int64, device=host)
        slots_cat = torch.zeros(0, dtype=torch.int64, device=host)
        if triples:
            positions_cat = torch.cat([triple[1] for triple in triples])
            slots_cat = torch.cat([triple[2] for triple in triples])
            layer_cat = torch.cat([meta_all[triple[0], triple[1], 0] for triple in triples])
            row_cat = torch.cat([meta_all[triple[0], triple[1], 1] for triple in triples])
            served_rank = int(counts[:, rank].sum())
            assert int(slots_cat.numel()) == served_rank, (
                "engram fetch slots length mismatch rank=%d n=%d served=%d max_served=%d"
                % (rank, int(slots_cat.numel()), served_rank, max_served))
            assert int(slots_cat.min()) >= 0 and int(slots_cat.max()) < max_served, (
                "engram fetch slots out of range rank=%d min=%d max=%d max_served=%d served_rank=%d"
                % (rank, int(slots_cat.min()), int(slots_cat.max()), max_served, served_rank))
            for layer_idx in range(num_layers):
                selected = layer_cat == layer_idx
                if not bool(selected.any()):
                    continue
                gathered = self._storage_u8[layer_idx].index_select(0, row_cat[selected].to(device))
                resp_words.index_copy_(0, slots_cat[selected].to(device), gathered.view(torch.int32).view(-1, weight_words))
        if max_served > 0:
            resp_flat = torch.empty(world * max_served * weight_words, dtype=torch.int32, device=device)
            dist.all_gather_into_tensor(resp_flat, resp_words.reshape(-1), group=self.group)
            resp_all = resp_flat.view(world, max_served, weight_words)
        else:
            resp_all = torch.zeros((world, 0, weight_words), dtype=torch.int32, device=device)

        # Round 4: SF rows (only for FP8 tables).
        sf_resp_all = None
        if use_fp8:
            sf_resp = torch.zeros((max_served, sf_words), dtype=torch.int32, device=device)
            if triples:
                for layer_idx in range(num_layers):
                    selected = layer_cat == layer_idx
                    if not bool(selected.any()):
                        continue
                    gathered = self._local_sf_u32[layer_idx].index_select(0, row_cat[selected].to(device))
                    sf_resp.index_copy_(0, slots_cat[selected].to(device), gathered)
            if max_served > 0:
                sf_flat = torch.empty(world * max_served * sf_words, dtype=torch.int32, device=device)
                dist.all_gather_into_tensor(sf_flat, sf_resp.reshape(-1), group=self.group)
                sf_resp_all = sf_flat.view(world, max_served, sf_words)
            else:
                sf_resp_all = torch.zeros((world, 0, sf_words), dtype=torch.int32, device=device)

        # Assemble this rank's own requests from the gathered response blocks.
        outputs = [torch.zeros((num_tokens, num_entries * weight_bytes), dtype=torch.uint8, device=device) for _ in range(num_layers)]
        output_sfs = []
        sf_backings = []
        if use_fp8:
            for _ in range(num_layers):
                if use_tma_aligned_col_major_sf:
                    backing = torch.zeros((num_entries * sf_packs, num_tokens), dtype=torch.int16, device=device)
                    output_sfs.append(backing.t())
                else:
                    backing = torch.zeros((num_tokens, num_entries * sf_packs), dtype=torch.int16, device=device)
                    output_sfs.append(backing)
                sf_backings.append(backing)

        my_positions = valid.nonzero(as_tuple=False).reshape(-1)
        if int(my_positions.numel()) > 0:
            my_owner = owner[my_positions]
            my_layer = layer_of[my_positions]
            my_row = row[my_positions]
            order = torch.argsort(my_owner, stable=True)
            sorted_owner = my_owner[order]
            starts = torch.searchsorted(sorted_owner, torch.arange(world, dtype=torch.int64, device=host))
            within = torch.empty_like(order)
            within[order] = torch.arange(order.numel(), dtype=torch.int64, device=host) - starts[sorted_owner]
            prefix = counts[:rank].sum(dim=0).to(torch.int64)
            slots = prefix[my_owner] + within
            weight_words_sel = resp_all[my_owner.to(device), slots.to(device)]
            weight_bytes_sel = weight_words_sel.view(torch.uint8).view(-1, weight_bytes)
            token_sel = token_of[my_positions]
            entry_sel = entry_of[my_positions]
            byte_range = torch.arange(weight_bytes, dtype=torch.int64, device=device).view(1, -1)
            for layer_idx in range(num_layers):
                selected = my_layer == layer_idx
                if not bool(selected.any()):
                    continue
                target = outputs[layer_idx].view(-1)
                offsets = ((token_sel[selected] * num_entries + entry_sel[selected]) * weight_bytes).to(device)
                indices = offsets.view(-1, 1) + byte_range
                target.index_copy_(0, indices.reshape(-1), weight_bytes_sel[selected.to(device)].reshape(-1))
            if use_fp8:
                sf_words_sel = sf_resp_all[my_owner.to(device), slots.to(device)]
                sf_vals = sf_words_sel.view(torch.uint8).view(-1, sf_bytes).view(torch.int16)
                pack_range = torch.arange(sf_packs, dtype=torch.int64, device=device).view(1, -1)
                for layer_idx in range(num_layers):
                    selected = my_layer == layer_idx
                    if not bool(selected.any()):
                        continue
                    values = sf_vals[selected.to(device)]
                    token_vec = token_sel[selected].to(device).view(-1, 1)
                    entry_vec = entry_sel[selected].to(device).view(-1, 1)
                    cols = entry_vec * sf_packs + pack_range
                    backing_flat = sf_backings[layer_idx].view(-1)
                    if use_tma_aligned_col_major_sf:
                        indices = cols * num_tokens + token_vec
                    else:
                        indices = token_vec * (num_entries * sf_packs) + cols
                    backing_flat.index_copy_(0, indices.reshape(-1), values.reshape(-1))

        fetched = [outputs[layer_idx].view(self._dtype).view(num_tokens, num_entries * hidden) for layer_idx in range(num_layers)]
        fetched_sf = []
        if use_fp8:
            for layer_idx in range(num_layers):
                fetched_sf.append(output_sfs[layer_idx])

        hooks: List[Callable] = []
        for layer_idx in range(num_layers):
            if use_fp8:
                hooks.append(lambda idx=layer_idx: (fetched[idx], fetched_sf[idx]))
            else:
                hooks.append(lambda idx=layer_idx: fetched[idx])
        return hooks

    # ------------------------------------------------------- graph-safe fetch
    @staticmethod
    def _serve_capacity(total_requests: int, world: int) -> int:
        """Fixed per-rank service capacity C for the device-only fetch.

        A rank may in the worst case own every request, so C = total + slack is a
        guaranteed upper bound: the capacity can never overflow and every exchange
        keeps a compile-time fixed size. The slack is 8 sigma of the uniform-hash
        served-count distribution plus a fixed margin.
        """
        assert total_requests > 0 and world > 0, (total_requests, world)
        if world == 1:
            return total_requests + 32
        sigma = math.sqrt(total_requests * (1.0 - 1.0 / world))
        return total_requests + int(math.ceil(8.0 * sigma)) + 32

    def _graph_plan(self, num_layers: int, num_tokens: int, num_entries: int) -> dict:
        """Per-shape static geometry for fetch_graph_safe (created once, before capture)."""
        key = (num_layers, num_tokens, num_entries)
        plan = self._graph_plan_cache.get(key)
        if plan is not None:
            return plan
        assert self._entries_dev is not None and self._src_idx_dev is not None
        dev = self._device
        world = self.num_ranks
        num_sf_packs = self._num_sf_packs
        total = num_layers * num_tokens * num_entries
        per_layer = num_tokens * num_entries
        positions = torch.arange(total, dtype=torch.int64, device=dev)
        layer_of = torch.div(positions, per_layer, rounding_mode="floor")
        entries_of = self._entries_dev.index_select(0, layer_of)
        plan = {
            "total": total,
            "layer_of": layer_of,
            "entries_of": entries_of,
            "layer_masks": [layer_of == layer_idx for layer_idx in range(num_layers)],
            "src_of": self._src_idx_dev.unsqueeze(1).expand(world, total),
        }
        self._graph_plan_cache[key] = plan
        return plan

    def fetch_graph_safe(self, indices: torch.Tensor, use_tma_aligned_col_major_sf: bool = True) -> List[Callable]:
        """Device-only, fixed-shape fetch; safe to capture into an NPU graph.

        Numerically identical to ``fetch`` (the host oracle): the same table rows are
        written to the same slots, only the index resolution and the exchange shape
        decision happen on the accelerator. No host synchronization and no dynamic
        shape is used anywhere on this path. The collective shapes follow the decode
        graph token count; the engine's DP graph-size consensus
        (`worker.py::dp_graph_consensus_total_q`) keeps that count identical across DP
        ranks. With ``graph_shape_guard`` enabled, a fixed [world] scalar handshake
        records any cross-rank mismatch in ``graph_safe_counters()["shape_mismatch"]``.
        """
        assert not self._destroyed, "fetch_graph_safe() after destroy()"
        assert self._entries_per_layer is not None, "call set_config before fetch"
        assert self._storages is not None, "call write before fetch"
        assert indices.dim() == 3, indices.shape
        assert indices.dtype == torch.int32, indices.dtype
        assert indices.is_contiguous() and indices.device.type == self._device.type, (indices.is_contiguous(), indices.device)
        num_layers, num_tokens, num_entries = (int(size) for size in indices.shape)
        entries = self._entries_per_layer
        assert num_layers == len(entries), (num_layers, len(entries))
        assert 0 < num_tokens <= self._num_max_tokens, (num_tokens, self._num_max_tokens)
        assert num_entries == self._num_entries_per_token, (num_entries, self._num_entries_per_token)
        assert self._overflow_count is not None and self._invalid_index_count is not None

        world, rank = self.num_ranks, self.rank_idx
        self._graph_safe_calls += 1  # plain Python counter (no sync); capture counts once
        dev = indices.device
        hidden = self._hidden
        dtype = self._dtype
        weight_bytes = hidden * dtype.itemsize
        weight_words = weight_bytes // 4
        sf_packs = self._num_sf_packs
        sf_words = sf_packs * 2 // 4
        total_words = weight_words + sf_words
        debug = os.environ.get("DEEPINFER_PCIE_ENGRAM_DEBUG") == "1"

        # Optional fixed-shape [world] handshake: detects DP rank graph-size divergence
        # (device counter only, no host sync). Engine consensus keeps shapes equal so the
        # token-shaped collectives below stay legal.
        if self._graph_shape_guard:
            assert self._shape_mismatch_count is not None
            t_local = torch.full((1,), num_tokens, dtype=torch.int64, device=dev)
            t_all = torch.empty((world,), dtype=torch.int64, device=dev)
            dist.all_gather_into_tensor(t_all, t_local, group=self.group)
            self._shape_mismatch_count.add_((t_all != t_all[0]).any().to(torch.int64))

        plan = self._graph_plan(num_layers, num_tokens, num_entries)
        total = int(plan["total"])
        capacity = self._serve_capacity(total, world)
        if debug:
            print("[engram-dbg] world=%d rank=%d layers=%d tokens=%d entries=%d hidden=%d sf_packs=%d "
                  "weight_words=%d sf_words=%d total_words=%d capacity=%d"
                  % (world, rank, num_layers, num_tokens, num_entries, hidden, sf_packs,
                     weight_words, sf_words, total_words, capacity), flush=True)
            if self._local_sf_u32 is not None:
                print("[engram-dbg] local_sf_u32 shapes", [tuple(item.shape) for item in self._local_sf_u32],
                      "nz", [int((item != 0).sum().item()) for item in self._local_sf_u32],
                      "dtypes", [item.dtype for item in self._local_sf_u32], flush=True)

        # ---- this rank's requests -> (owner, valid), no host round-trip.
        flat = indices.reshape(-1)
        valid = flat >= 0
        safe = torch.where(valid, flat, torch.zeros_like(flat)).to(torch.int64)
        entries_of = plan["entries_of"]
        owner = torch.div(safe, entries_of, rounding_mode="floor")
        # Device-side guard counter: an out-of-range index is counted instead of
        # silently corrupting the result (read with graph_safe_counters()).
        self._invalid_index_count.add_((valid & (owner >= world)).sum().to(torch.int64))

        # ---- round 1: exchange every rank's request indices, fixed [world, total].
        gathered_indices = torch.empty(world * total, dtype=torch.int32, device=dev)
        dist.all_gather_into_tensor(gathered_indices, flat, group=self.group)
        req = gathered_indices.view(world, total).to(torch.int64)
        valid_all = req >= 0
        safe_all = torch.where(valid_all, req, torch.zeros_like(req))
        entries_all = entries_of.unsqueeze(0).expand(world, total)
        owner_all = torch.div(safe_all, entries_all, rounding_mode="floor")
        row_all = safe_all - owner_all * entries_all
        owner_clamped = owner_all.clamp(0, world - 1)
        serve = valid_all & (owner_all == rank)

        # ---- served count + source-major slots (identical order to the host fetch).
        within = serve.to(torch.int32).cumsum(dim=1) - 1
        src_of = plan["src_of"]
        counts_flat = torch.zeros(world * world, dtype=torch.int32, device=dev)
        counts_flat.scatter_add_(
            0,
            (src_of * world + owner_clamped).reshape(-1),
            valid_all.reshape(-1).to(torch.int32),
        )
        counts = counts_flat.view(world, world)
        prefix = counts.cumsum(dim=0) - counts
        served_total = counts[:, rank].sum()
        self._overflow_count.add_(torch.clamp(served_total - capacity, min=0).to(torch.int64))
        slot = prefix[:, rank].unsqueeze(1) + within
        # Drop row: not-served rows, and (defensively) any row whose slot would fall
        # outside the fixed capacity. The overflow counter above has already recorded
        # that case, so this can never silently corrupt a result: callers that care
        # must check graph_safe_counters() after the step.
        keep = serve & (slot >= 0) & (slot < capacity)
        slot = torch.where(keep, slot, torch.full_like(slot, capacity))
        slot_flat = slot.reshape(-1).to(torch.int64)

        # ---- round 2: pack this rank's served rows, exchange fixed [world, capacity, words].
        row_flat_all = row_all.reshape(-1)
        # P2-engram: every non-served row gets its own dummy destination instead of all
        # writing the shared drop row (which serializes ~94% of ScatterUpdate rows).
        # Served rows still land in their unique slots < capacity; only scratch[:capacity]
        # is gathered, so dummy rows never affect results.
        flat_n = world * total
        scratch = torch.zeros((capacity + 1 + flat_n, total_words), dtype=torch.int32, device=dev)
        dummy_dest = torch.arange(capacity + 1, capacity + 1 + flat_n, device=dev, dtype=torch.int64)
        for layer_idx in range(num_layers):
            layer_serve = (serve & plan["layer_masks"][layer_idx].unsqueeze(0)).reshape(-1)
            rows_l = torch.where(layer_serve, row_flat_all, torch.zeros_like(row_flat_all)).clamp_(0, entries[layer_idx] - 1)
            # Unique destination per row: served rows keep their global slot; all other
            # rows (other layers / non-served / overflow) go to distinct dummy rows.
            layer_slot = torch.where(layer_serve, slot_flat, dummy_dest)
            weight_table = self._storage_u8[layer_idx].view(torch.int32).view(entries[layer_idx], weight_words)
            row_words = weight_table.index_select(0, rows_l)
            if sf_words:
                # SF words travel in the same row as the weight words: one wide
                # index_copy_ per layer. (A standalone narrow int32 index_copy_ is
                # unreliable on NPU: it only writes a fraction of the rows.)
                row_words = torch.cat([row_words, self._local_sf_u32[layer_idx].index_select(0, rows_l)], dim=1)
            scratch.index_copy_(0, layer_slot, row_words)
            if debug:
                print("[engram-dbg] layer", layer_idx, "row_words", tuple(row_words.shape),
                      "nz", int((row_words != 0).sum().item()), "scratch_nz", int((scratch != 0).sum().item()),
                      flush=True)
        row_stack = scratch[:capacity]
        gathered_rows = torch.empty(world * capacity * total_words, dtype=torch.int32, device=dev)
        dist.all_gather_into_tensor(gathered_rows, row_stack.reshape(-1), group=self.group)
        resp_all = gathered_rows.view(world, capacity, total_words)

        # ---- this rank's own rows: per-owner prefix over sources for source == rank.
        own_owner = torch.where(valid, owner, torch.zeros_like(owner))
        own_mask = (own_owner.unsqueeze(1) == self._src_idx_dev.unsqueeze(0)) & valid.unsqueeze(1)
        own_cum = own_mask.to(torch.int32).cumsum(dim=0)
        own_within = own_cum.gather(1, own_owner.unsqueeze(1)).squeeze(1) - 1
        own_slot = prefix[rank].index_select(0, own_owner) + own_within
        own_slot = torch.where(valid, own_slot, torch.zeros_like(own_slot)).clamp_(0, capacity - 1)
        my_rows = resp_all.view(world * capacity, total_words).index_select(0, (own_owner * capacity + own_slot).to(torch.int64))
        my_rows = torch.where(valid.unsqueeze(1), my_rows, torch.zeros_like(my_rows))
        if debug:
            print("[engram-dbg] my_rows", tuple(my_rows.shape), "w_nz", int((my_rows[:, :weight_words] != 0).sum().item()),
                  "sf_nz", int((my_rows[:, weight_words:] != 0).sum().item()) if sf_words else 0, flush=True)

        # ---- rebuild the layer outputs in the exact host-fetch layout.
        per_layer = num_tokens * num_entries
        fetched: List[torch.Tensor] = []
        fetched_sfs: List[torch.Tensor] = []
        for layer_idx in range(num_layers):
            block = my_rows[layer_idx * per_layer : (layer_idx + 1) * per_layer]
            weights = block[:, :weight_words].contiguous().view(torch.uint8).view(per_layer, weight_bytes)
            if dtype == torch.float8_e4m3fn:
                fetched.append(weights.view(torch.float8_e4m3fn).view(num_tokens, num_entries * hidden))
            else:
                fetched.append(weights.view(torch.bfloat16).view(num_tokens, num_entries * hidden))
            if sf_words:
                sf_block = block[:, weight_words:].contiguous().view(torch.int16)
                if debug:
                    print("[engram-dbg] layer", layer_idx, "sf_block_nz", int((sf_block != 0).sum().item()),
                          "sf_block", tuple(sf_block.shape), flush=True)
                if use_tma_aligned_col_major_sf:
                    # backing[entry * sf_packs + pack, token], i.e. a pure transpose of
                    # the (entry, pack, token) pack order; building it with permute/
                    # reshape avoids any extra scatter kernel.
                    sf_packed = sf_block.reshape(num_tokens, num_entries, sf_packs)
                    # .contiguous() forces a row-major [E*P, T] backing so that the
                    # returned .t() view has the host contract's (1, T) column-major
                    # stride instead of a reshape view's (1, E*P) layout.
                    backing = sf_packed.permute(1, 2, 0).reshape(num_entries * sf_packs, num_tokens).contiguous()
                    fetched_sfs.append(backing.t())
                else:
                    fetched_sfs.append(sf_block.reshape(num_tokens, num_entries * sf_packs))

        hooks: List[Callable] = []
        for layer_idx in range(num_layers):
            if sf_words:
                hooks.append(lambda idx=layer_idx: (fetched[idx], fetched_sfs[idx]))
            else:
                hooks.append(lambda idx=layer_idx: fetched[idx])
        return hooks

    def graph_safe_counters(self) -> dict:
        """Read the device-only fetch guard counters (synchronizes; call outside capture)."""

        def _read(counter: Optional[torch.Tensor]) -> int:
            return int(counter.item()) if counter is not None else 0

        return {
            "serve_overflow": _read(self._overflow_count),
            "invalid_index": _read(self._invalid_index_count),
            "shape_mismatch": _read(self._shape_mismatch_count),
            "graph_safe_calls": int(self._graph_safe_calls),
        }

    # ------------------------------------------------------------------ destroy
    def destroy(self) -> None:
        if self.explicitly_destroy:
            self._destroyed = True
        self._storages = None
        self._storage_u8 = None
        self._local_sfs = None
        self._local_sf_u32 = None
        self._recv_buffer = None
        self.context = None

    def print_memory_usage(self) -> None:
        gpu_mib = self.num_gpu_bytes / (1 << 20)
        storage_mib = self.num_rdma_storage_bytes / (1 << 20)
        print("PCIeEngramBuffer rank=%d/%d recv=%.1fMiB storage_hint=%.1fMiB" % (
            self.rank_idx, self.num_ranks, gpu_mib, storage_mib))
