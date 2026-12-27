#!/usr/bin/env python3
"""Automated verification of all 5 Reproducible Capstones (CLI scripts, .ipynb notebooks, and procedures)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SLUGS = [
    "01_8_paradigm_quadtree_hyperrealism",
    "02_bidirectional_ensemble_and_cinema_finishing",
    "03_contour_octree_micromodel_hypernet_agentic",
    "04_embedding_region_recolor_vton_and_face_studio",
    "05_siggraph_frontier_aniso_optics_cvt_pareto_restir",
]


class TestFiveCapstones(unittest.TestCase):
    def test_all_files_and_notebooks_valid(self):
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "capstones", "recreate_all_capstones.sh")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "capstones", "README.md")))
        for sl in SLUGS:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, "capstones", f"capstone_{sl}.py")))
            self.assertTrue(os.path.isfile(os.path.join(ROOT, "capstones", "procedures", f"PROCEDURE_{sl}.md")))
            nb_p = os.path.join(ROOT, "capstones", "notebooks", f"{sl}.ipynb")
            self.assertTrue(os.path.isfile(nb_p))
            with open(nb_p, "r", encoding="utf-8") as fh:
                nb = json.load(fh)
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(len(nb.get("cells", [])), 4)

    def test_execute_capstone_04_and_notebook_04(self):
        from capstones.capstone_04_embedding_region_recolor_vton_and_face_studio import recreate_capstone_04

        with tempfile.TemporaryDirectory() as td:
            rcp = recreate_capstone_04(td)
            self.assertEqual(rcp["status"], "PASS")
            self.assertEqual(rcp["transformations_verified"], 6)
            self.assertEqual(rcp["quality_gates_passed"], 9)
            self.assertEqual(rcp["comfyui_workflows_verified"], 4)
            self.assertTrue(rcp["comfyui_deterministic_double_run"])

        nb_p = os.path.join(ROOT, "capstones", "notebooks", "04_embedding_region_recolor_vton_and_face_studio.ipynb")
        with open(nb_p, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        ns = {"__name__": "__main__"}
        for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
            exec(compile("".join(cell["source"]), f"nb04:cell_{idx}", "exec"), ns)


if __name__ == "__main__":
    unittest.main()
