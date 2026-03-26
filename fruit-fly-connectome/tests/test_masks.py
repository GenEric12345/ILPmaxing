from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hub_graph import make_hub_mask, make_upload_mask


class MaskTests(unittest.TestCase):
    def test_hub_mask_shape_and_nontrivial_structure(self) -> None:
        mask = make_hub_mask(
            n_hubs=8,
            n_rich_hubs=4,
            n_communities=4,
            seed=3,
            variant="fly",
        )
        self.assertEqual(mask.shape, (8, 8))
        self.assertTrue(mask.diag().all())
        off_diagonal = mask.clone()
        off_diagonal.fill_diagonal_(False)
        self.assertTrue(off_diagonal.any())

    def test_upload_mask_restricts_some_connections(self) -> None:
        upload = make_upload_mask(
            n_modules=4,
            gateways_per_module=2,
            n_hubs=8,
            n_rich_hubs=4,
            n_communities=4,
            variant="fly",
            seed=5,
        )
        self.assertEqual(upload.shape, (8, 8))
        self.assertTrue((~upload).any())


if __name__ == "__main__":
    unittest.main()
