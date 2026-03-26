from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


def make_hub_mask(
    n_hubs: int,
    n_rich_hubs: int,
    n_communities: int,
    seed: int,
    variant: str = "fly",
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mask = torch.zeros(n_hubs, n_hubs, dtype=torch.bool)
    rich = list(range(min(n_rich_hubs, n_hubs)))
    relay = list(range(len(rich), n_hubs))

    if variant == "full":
        mask.fill_(True)
        mask.fill_diagonal_(True)
        return mask

    if variant in {"fly", "random", "no_rich_club", "no_communities"}:
        if variant != "no_rich_club":
            for i in rich:
                for j in rich:
                    if i != j:
                        mask[i, j] = True

        relay_comm = {hub: (hub - len(rich)) % max(n_communities, 1) for hub in relay}
        for hub in relay:
            for rich_hub in rich:
                connect = torch.rand(1, generator=gen).item() < 0.3
                if variant == "random":
                    connect = torch.rand(1, generator=gen).item() < 0.2
                if connect:
                    mask[hub, rich_hub] = True
                    mask[rich_hub, hub] = True

            for other in relay:
                if hub == other:
                    continue
                if variant == "random":
                    prob = 0.08
                elif variant == "no_communities":
                    prob = 0.2
                else:
                    same_comm = relay_comm[hub] == relay_comm[other]
                    prob = 0.2 if same_comm else 0.03
                if torch.rand(1, generator=gen).item() < prob:
                    mask[hub, other] = True
        mask.fill_diagonal_(True)
        empty = ~mask.any(dim=-1)
        if empty.any():
            mask[empty, 0] = True
        return mask

    raise ValueError(f"Unknown hub graph variant: {variant}")


def make_upload_mask(
    n_modules: int,
    gateways_per_module: int,
    n_hubs: int,
    n_rich_hubs: int,
    n_communities: int,
    variant: str,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + n_modules)
    total_gateways = n_modules * gateways_per_module
    mask = torch.zeros(n_hubs, total_gateways, dtype=torch.bool)
    rich_count = min(n_rich_hubs, n_hubs)

    for module_idx in range(n_modules):
        start = module_idx * gateways_per_module
        end = start + gateways_per_module
        module_comm = module_idx % max(n_communities, 1)
        if rich_count > 0 and variant != "random":
            mask[:rich_count, start:end] = True

        for hub in range(rich_count, n_hubs):
            hub_comm = (hub - rich_count) % max(n_communities, 1)
            if variant == "random":
                allowed = torch.rand(1, generator=gen).item() < 0.25
            elif variant == "no_communities":
                allowed = True
            else:
                allowed = hub_comm == module_comm or torch.rand(1, generator=gen).item() < 0.05
            if allowed:
                mask[hub, start:end] = True

    if variant == "random" and rich_count > 0:
        mask[:rich_count] = torch.rand(rich_count, total_gateways, generator=gen) < 0.25
    empty = ~mask.any(dim=-1)
    if empty.any():
        mask[empty, 0] = True
    return mask


class HubGraphRouting(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        n_hubs: int,
        n_rich_hubs: int,
        n_communities: int,
        hub_rounds: int,
        graph_seed: int,
        variant: str,
    ) -> None:
        super().__init__()
        self.n_hubs = n_hubs
        self.n_rich_hubs = n_rich_hubs
        self.n_communities = n_communities
        self.hub_rounds = hub_rounds
        self.graph_seed = graph_seed
        self.variant = variant

        self.hub_seed = nn.Parameter(torch.randn(1, n_hubs, d_model) * 0.02)
        self.upload_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.hub_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.download_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        hub_mask = make_hub_mask(
            n_hubs=n_hubs,
            n_rich_hubs=n_rich_hubs,
            n_communities=n_communities,
            seed=graph_seed,
            variant=variant,
        )
        self.register_buffer("hub_allow_mask", hub_mask, persistent=False)

    def forward(
        self,
        gateways: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        batch, n_modules, gateways_per_module, d_model = gateways.shape
        flat_gateways = gateways.reshape(batch, n_modules * gateways_per_module, d_model)
        upload_allow = make_upload_mask(
            n_modules=n_modules,
            gateways_per_module=gateways_per_module,
            n_hubs=self.n_hubs,
            n_rich_hubs=self.n_rich_hubs,
            n_communities=self.n_communities,
            variant=self.variant,
            seed=self.graph_seed,
        ).to(gateways.device)

        hubs = self.hub_seed.expand(batch, -1, -1)
        hubs, upload_weights = self.upload_attn(
            hubs,
            flat_gateways,
            flat_gateways,
            attn_mask=~upload_allow,
            need_weights=need_weights,
            average_attn_weights=False,
        )

        hub_weights = None
        for _ in range(self.hub_rounds):
            hubs_delta, hub_weights = self.hub_attn(
                hubs,
                hubs,
                hubs,
                attn_mask=~self.hub_allow_mask.to(hubs.device),
                need_weights=need_weights,
                average_attn_weights=False,
            )
            hubs = hubs + hubs_delta

        download_allow = upload_allow.transpose(0, 1)
        flat_gateways_delta, download_weights = self.download_attn(
            flat_gateways,
            hubs,
            hubs,
            attn_mask=~download_allow,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        flat_gateways = flat_gateways + flat_gateways_delta
        gateways = flat_gateways.reshape(batch, n_modules, gateways_per_module, d_model)

        diag: Dict[str, torch.Tensor] = {}
        if upload_weights is not None:
            diag["upload_attn_weights"] = upload_weights
        if hub_weights is not None:
            diag["hub_attn_weights"] = hub_weights
        if download_weights is not None:
            diag["download_attn_weights"] = download_weights
        diag["hub_allow_mask"] = self.hub_allow_mask.to(hubs.device)
        diag["upload_allow_mask"] = upload_allow
        return gateways, hubs, diag
