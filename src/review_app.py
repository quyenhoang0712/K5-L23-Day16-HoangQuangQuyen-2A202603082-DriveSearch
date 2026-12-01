"""Gradio blind human evaluation tool for Day16-DriveSearch (Phase 4.2 & Phase 4.4).

Features:
- Displays original full-resolution images cleanly (development by default; candidate strictly gated
  behind an officially verified parameter_lock.json with parameters_locked=true).
- Shows image_id, review progress, and visual statistics without ever revealing ranking scores,
  method names, CLIP similarities, or YOLO predictions during review.
- 4 evaluation buttons (Positive, Negative, Uncertain, Outside Scope) + Previous, Next, Undo.
- Keyboard shortcuts: 1 (Positive), 2 (Negative), 3 (Uncertain), 4 (Outside Scope), ArrowLeft, ArrowRight, Z.
- Auto-saves every decision atomically and resumes from the first pending image in the active mode.
- Candidate mode supports:
    * Mode B1 (default): Pooled Top-20 Combined (64 unique images across all 6 methods)
    * Mode B2: Pooled Top-20 Cross-Domain (89 unique images adding per-domain Top-20 slices)
    * Mode A: Full 160-image candidate pool
- Computes fixed-denominator Precision@5/10/20 (and cross-domain slices in candidate mode) without
  fabricating scores when any Top-K image remains unreviewed.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path
from typing import Any

import gradio as gr

from src.candidate_evaluation import (
    _load_candidate_sources,
    compute_pooled_top_k_ids,
    ensure_candidate_review_csv,
    evaluate_candidate_precision,
    load_verified_parameter_lock,
)
from src.evaluate_development import evaluate_development_precision, normalize_review_label
from src.utils import load_config, resolve_path

REVIEW_FIELDNAMES = [
    "review_order",
    "image_id",
    "file_name",
    "relative_path",
    "review_status",
    "visual_person_present",
    "visual_car_present",
    "visual_person_next_to_car",
    "edge_case_type",
    "reviewer_notes",
]

SHORTCUT_JS = """
() => {
  if (window.__driveSearchShortcutsBound) return;
  window.__driveSearchShortcutsBound = true;
  document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || (e.target && e.target.isContentEditable)) {
      return;
    }
    const map = {
      '1': 'btn-positive',
      '2': 'btn-negative',
      '3': 'btn-uncertain',
      '4': 'btn-outside',
      'ArrowLeft': 'btn-prev',
      'ArrowRight': 'btn-next',
      'z': 'btn-undo',
      'Z': 'btn-undo'
    };
    const targetId = map[e.key];
    if (targetId) {
      const container = document.getElementById(targetId);
      const btn = container ? (container.tagName === 'BUTTON' ? container : container.querySelector('button')) : null;
      if (btn) {
        e.preventDefault();
        btn.click();
      }
    }
  });
}
"""


class ReviewSessionStore:
    """Thread-safe / atomic CSV state store for blind human image review."""

    def __init__(
        self,
        review_csv_path: Path,
        project_root: Path,
        allowed_split: str = "development",
        parameter_lock_path: Path | None = None,
    ) -> None:
        if allowed_split == "candidate":
            if parameter_lock_path is None:
                raise PermissionError("Candidate review requires a verified parameter_lock.json.")
            load_verified_parameter_lock(parameter_lock_path)
            expected_prefix = "data/candidate/images/"
        elif allowed_split == "development":
            expected_prefix = "data/development/images/"
        else:
            raise ValueError(f"Unsupported review split: {allowed_split!r}")

        self.allowed_split = allowed_split
        self.review_csv_path = review_csv_path
        self.project_root = project_root
        self.history_stack: list[tuple[int, dict[str, str], dict[str, str]]] = []
        self.rows = self._load_rows()
        for row in self.rows:
            if not str(row["relative_path"]).startswith(expected_prefix):
                raise PermissionError(
                    f"Non-{allowed_split} image blocked from review tool: {row['relative_path']}"
                )

    def _load_rows(self) -> list[dict[str, str]]:
        if not self.review_csv_path.is_file():
            raise FileNotFoundError(f"Review CSV not found: {self.review_csv_path}")
        with self.review_csv_path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _save_decision(self, index: int, expected: dict[str, str], updated: dict[str, str]) -> None:
        # An older review window must never replace decisions for other images.
        lock_path = self.review_csv_path.with_suffix(".csv.lock")
        with lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = self._load_rows()
            if rows[index] != expected:
                self.rows = rows
                raise ValueError("This review changed on disk. Reopen the image before saving.")
            rows[index] = updated
            tmp_path = self.review_csv_path.with_suffix(".csv.tmp")
            with tmp_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            tmp_path.replace(self.review_csv_path)
            self.rows = rows

    def visible_indices(self, uncertain_only: bool, pool_ids: set[str] | None = None) -> list[int]:
        indices: list[int] = []
        for idx, row in enumerate(self.rows):
            if pool_ids is not None and row["image_id"] not in pool_ids:
                continue
            if uncertain_only and normalize_review_label(row) != "uncertain":
                continue
            indices.append(idx)
        return indices

    def first_pending_index(self, pool_ids: set[str] | None = None) -> int:
        visible = self.visible_indices(uncertain_only=False, pool_ids=pool_ids)
        for idx in visible:
            if normalize_review_label(self.rows[idx]) == "pending":
                return idx
        return visible[0] if visible else 0

    def find_image(self, image_id: str, uncertain_only: bool, pool_ids: set[str] | None = None) -> int | None:
        wanted = image_id.strip().casefold()
        return next(
            (
                i
                for i in self.visible_indices(uncertain_only, pool_ids=pool_ids)
                if self.rows[i]["image_id"].casefold() == wanted
            ),
            None,
        )

    def navigate(
        self,
        index: int,
        step: int,
        uncertain_only: bool,
        pool_ids: set[str] | None = None,
    ) -> int:
        visible = self.visible_indices(uncertain_only, pool_ids=pool_ids)
        if not visible:
            return -1
        if index not in visible:
            return next((i for i in visible if i >= index), visible[-1])
        pos = max(0, min(len(visible) - 1, visible.index(index) + step))
        return visible[pos]

    def get_stats(self, pool_ids: set[str] | None = None) -> dict[str, int]:
        counts = {
            "total": 0,
            "reviewed": 0,
            "pending": 0,
            "positive": 0,
            "negative": 0,
            "uncertain": 0,
            "outside_scope": 0,
        }
        for row in self.rows:
            if pool_ids is not None and row["image_id"] not in pool_ids:
                continue
            counts["total"] += 1
            lbl = normalize_review_label(row)
            counts[lbl] = counts.get(lbl, 0) + 1
            if lbl != "pending":
                counts["reviewed"] += 1
        return counts

    def apply_judgment(self, index: int, judgment: str, notes: str = "") -> int:
        if not (0 <= index < len(self.rows)):
            raise IndexError(f"Invalid review index {index}")

        prev_snapshot = dict(self.rows[index])
        row = dict(prev_snapshot)
        row["review_status"] = "REVIEWED"
        row["reviewer_notes"] = notes.strip()

        if judgment == "positive":
            row["visual_person_present"] = "1"
            row["visual_car_present"] = "1"
            row["visual_person_next_to_car"] = "1"
            row["edge_case_type"] = "in_scope_positive"
        elif judgment == "negative":
            row["visual_person_present"] = ""
            row["visual_car_present"] = ""
            row["visual_person_next_to_car"] = "0"
            row["edge_case_type"] = "in_scope_negative"
        elif judgment == "uncertain":
            row["visual_person_present"] = ""
            row["visual_car_present"] = ""
            row["visual_person_next_to_car"] = "-1"
            row["edge_case_type"] = "uncertain"
        elif judgment == "outside_scope":
            row["visual_person_present"] = "0"
            row["visual_car_present"] = "0"
            row["visual_person_next_to_car"] = "0"
            row["edge_case_type"] = "outside_scope"
        else:
            raise ValueError(f"Unsupported judgment: {judgment!r}")

        self._save_decision(index, prev_snapshot, row)
        self.history_stack.append((index, prev_snapshot, row))
        next_idx = index + 1 if index + 1 < len(self.rows) else index
        return next_idx

    def undo(self, current_index: int) -> int:
        if not self.history_stack:
            return current_index
        prev_index, prev_row, applied_row = self.history_stack[-1]
        self._save_decision(prev_index, applied_row, prev_row)
        self.history_stack.pop()
        return prev_index

    def format_view(
        self,
        index: int,
        pool_ids: set[str] | None = None,
        mode_note: str | None = None,
    ) -> tuple[str, str, str, str, str]:
        row = self.rows[index]
        stats = self.get_stats(pool_ids=pool_ids)
        overall_stats = self.get_stats(pool_ids=None)
        visible = self.visible_indices(uncertain_only=False, pool_ids=pool_ids)
        pos_in_mode = visible.index(index) + 1 if index in visible else index + 1
        lbl = normalize_review_label(row)
        lbl_display = {
            "pending": "PENDING REVIEW",
            "positive": "Positive (1)",
            "negative": "Negative (2)",
            "uncertain": "Uncertain (3)",
            "outside_scope": "Outside Scope (4)",
        }.get(lbl, lbl)

        img_path = str(self.project_root / row["relative_path"])
        header_md = (
            f"### Image {pos_in_mode} / {stats['total']}  |  "
            f"`image_id`: **{row['image_id']}**  |  "
            f"Current Status: **{lbl_display}**"
        )
        stats_md = (
            f"**Mode Progress:** `{stats['reviewed']} / {stats['total']}` reviewed (`{stats['pending']}` pending)  |  "
            f"**Positive:** `{stats['positive']}` | "
            f"**Negative:** `{stats['negative']}` | "
            f"**Uncertain:** `{stats['uncertain']}` | "
            f"**Outside Scope:** `{stats['outside_scope']}`"
        )
        if pool_ids is not None:
            stats_md += f"  \n**Overall Candidate Pool:** `{overall_stats['reviewed']} / {overall_stats['total']}` reviewed"
        if mode_note:
            stats_md += f"  \n*{mode_note}*"
        return img_path, header_md, stats_md, row.get("reviewer_notes", ""), f"`{row['file_name']}`"


def build_gradio_app(
    config_path: str | Path = "configs/search.yaml",
    project_root: Path | None = None,
    mode: str | None = None,
) -> gr.Blocks:
    """Create the Gradio blind human review & Precision@K evaluation app."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    active_mode = mode or str(config.get("experiment", {}).get("active_split", "development"))
    guideline_path = root / "evaluation" / "relevance_guideline.md"
    guideline_text = guideline_path.read_text(encoding="utf-8") if guideline_path.is_file() else ""

    pool_map: dict[str, set[str] | None] = {"full": None}
    mode_notes: dict[str, str] = {}
    default_mode_label = "Mode A — Full Split"

    if active_mode == "candidate":
        lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
        load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)
        ensure_candidate_review_csv(config_path=config_path, project_root=root)
        review_csv_path = resolve_path(root, config["paths"]["candidate_review_csv"])
        cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
        sources = _load_candidate_sources(config, root)
        pooled_comb = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=False)
        pooled_cross = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=True)

        lbl_b1 = f"Mode B1 — Quick Pooled Top-20 Combined ({len(pooled_comb)} unique images)"
        lbl_b2 = f"Mode B2 — Cross-Domain Pooled Top-20 ({len(pooled_cross)} unique images)"
        lbl_a = "Mode A — Full Candidate Pool (160 images)"
        pool_map = {lbl_b2: pooled_cross, lbl_b1: pooled_comb, lbl_a: None}
        mode_notes = {
            lbl_b2: (
                "Pooled Top-K evaluation only (Combined + BDD100K Top-20 + Wikimedia Commons Top-20 across 6 methods). "
                "Enables per-domain Precision@K; Recall/mAP cannot be computed without full 160-image labels."
            ),
            lbl_b1: (
                "Pooled Top-K evaluation only (Combined Top-20 union across 6 methods). "
                "Does NOT establish full 160-image ground truth; Recall/mAP cannot be computed."
            ),
            lbl_a: "Full 160-image blind candidate review (80 BDD100K + 80 Wikimedia Commons, shuffled with seed 82).",
        }
        default_mode_label = lbl_b2
        store = ReviewSessionStore(
            review_csv_path=review_csv_path,
            project_root=root,
            allowed_split="candidate",
            parameter_lock_path=lock_path,
        )
        title_str = "Day16-DriveSearch — Phase 4.4 Blind Candidate Evaluation"
        banner_md = (
            "# Day16-DriveSearch — Blind Candidate Review Tool (Locked Seed 82)\n"
            "Target Situation: **\"A person next to a car\" / \"Người ở cạnh ô tô\"**  \n"
            "*Development labels remain untouched. Shortcuts: `[1]` Positive, `[2]` Negative, "
            "`[3]` Uncertain, `[4]` Outside Scope, `[←]` Previous, `[→]` Next, `[Z]` Undo. "
            "Method names, scores, ranks, and YOLO detections are hidden.*"
        )
        review_tab_label = "1. Blind Candidate Review"
        eval_tab_label = "2. Candidate Precision@K & Cross-Domain"
        eval_desc_md = (
            "Computes **Precision@5**, **Precision@10**, and **Precision@20** across all 6 locked methods "
            "(Combined, BDD100K, Wikimedia Commons). Pending Top-K images block that metric cleanly (never fabricated); "
            "Recall/mAP are disabled unless all 160 candidate images are reviewed."
        )
        eval_btn_label = "Compute Candidate Precision@5 / 10 / 20 & Cross-Domain Report"
    else:
        review_csv_path = resolve_path(root, config["paths"]["development_review_csv"])
        store = ReviewSessionStore(
            review_csv_path=review_csv_path,
            project_root=root,
            allowed_split="development",
        )
        pool_map = {default_mode_label: None}
        mode_notes = {default_mode_label: ""}
        title_str = "Day16-DriveSearch — Phase 4.2 Human Review"
        banner_md = (
            "# Day16-DriveSearch — Blind Development Review Tool (40 Images)\n"
            "Target Situation: **\"A person next to a car\" / \"Người ở cạnh ô tô\"**  \n"
            "*Shortcuts: `[1]` Positive, `[2]` Negative, `[3]` Uncertain, `[4]` Outside Scope, "
            "`[←]` Previous, `[→]` Next, `[Z]` Undo. Ranking scores, CLIP, and YOLO outputs are hidden.*"
        )
        review_tab_label = "1. Blind Review (40 Development Images)"
        eval_tab_label = "2. Development Precision@K (Unlocked After 40 Reviews)"
        eval_desc_md = (
            "Computes **Precision@5**, **Precision@10**, and **Precision@20** for V1–V4 on `development` "
            "after all 40 reviews. Uncertain results show lower and upper bounds. Outside Scope counts zero at fixed K."
        )
        eval_btn_label = "Compute Development Precision@5 / 10 / 20"

    initial_pool = pool_map[default_mode_label]
    initial_note = mode_notes[default_mode_label]

    with gr.Blocks(title=title_str, js=SHORTCUT_JS) as demo:
        initial_idx = store.first_pending_index(pool_ids=initial_pool)
        idx_state = gr.State(value=initial_idx)

        gr.Markdown(banner_md)

        with gr.Tabs():
            with gr.Tab(review_tab_label):
                mode_selector = gr.Radio(
                    choices=list(pool_map.keys()),
                    value=default_mode_label,
                    label="Review Scope Mode",
                    visible=(active_mode == "candidate"),
                )
                init_img, init_header, init_stats, init_notes, init_fname = store.format_view(
                    initial_idx, pool_ids=initial_pool, mode_note=initial_note
                )
                header_md = gr.Markdown(init_header)
                stats_md = gr.Markdown(init_stats)

                with gr.Row():
                    id_box = gr.Textbox(label="Find by exact image_id", lines=1)
                    find_button = gr.Button("Find")
                    uncertain_only = gr.Checkbox(label="Uncertain only", value=False)

                image_view = gr.Image(value=init_img, type="filepath", height=540, show_label=False)
                fname_md = gr.Markdown(init_fname)

                with gr.Row():
                    btn_pos = gr.Button("1 — Positive (Người ở cạnh ô tô)", variant="primary", elem_id="btn-positive")
                    btn_neg = gr.Button("2 — Negative (Không có tình huống)", variant="secondary", elem_id="btn-negative")
                    btn_unc = gr.Button("3 — Uncertain (Chưa đủ căn cứ)", variant="secondary", elem_id="btn-uncertain")
                    btn_out = gr.Button("4 — Outside Scope (Ngoài giao thông)", variant="stop", elem_id="btn-outside")

                with gr.Row():
                    btn_prev = gr.Button("← Previous", elem_id="btn-prev")
                    btn_next = gr.Button("Next →", elem_id="btn-next")
                    btn_undo = gr.Button("Undo (Z)", elem_id="btn-undo")

                notes_box = gr.Textbox(value=init_notes, label="Reviewer Notes (optional)", lines=2)

                with gr.Accordion("Visual Relevance Guideline (evaluation/relevance_guideline.md)", open=False):
                    gr.Markdown(guideline_text)

                def _resolve_pool(selected_label: str) -> tuple[set[str] | None, str]:
                    return pool_map.get(selected_label, initial_pool), mode_notes.get(selected_label, "")

                def _render_at(new_idx: int, selected_label: str):
                    pool_ids, note = _resolve_pool(selected_label)
                    if new_idx == -1:
                        return -1, None, "No images match the active filter.", "", "", ""
                    return new_idx, *store.format_view(new_idx, pool_ids=pool_ids, mode_note=note)

                def _judge(judgment: str, index: int, notes: str, filtered: bool, selected_label: str):
                    pool_ids, _ = _resolve_pool(selected_label)
                    if index not in store.visible_indices(filtered, pool_ids=pool_ids):
                        return _render_at(store.navigate(index, 0, filtered, pool_ids=pool_ids), selected_label)
                    store.apply_judgment(index, judgment, notes)
                    next_idx = store.navigate(index, 1, filtered, pool_ids=pool_ids)
                    return _render_at(next_idx, selected_label)

                def _find(value: str, filtered: bool, selected_label: str):
                    pool_ids, _ = _resolve_pool(selected_label)
                    match = store.find_image(value, filtered, pool_ids=pool_ids)
                    if match is None:
                        gr.Info("No matching image in the current mode/filter.")
                        return tuple(gr.skip() for _ in outputs)
                    return _render_at(match, selected_label)

                def _switch_mode(selected_label: str, filtered: bool):
                    pool_ids, _ = _resolve_pool(selected_label)
                    target = store.first_pending_index(pool_ids=pool_ids)
                    if filtered:
                        target = store.navigate(target, 0, True, pool_ids=pool_ids)
                    return _render_at(target, selected_label)

                outputs = [idx_state, image_view, header_md, stats_md, notes_box, fname_md]
                nav_inputs = [idx_state, uncertain_only, mode_selector]
                for button, judgment in (
                    (btn_pos, "positive"),
                    (btn_neg, "negative"),
                    (btn_unc, "uncertain"),
                    (btn_out, "outside_scope"),
                ):
                    button.click(
                        partial(_judge, judgment),
                        [idx_state, notes_box, uncertain_only, mode_selector],
                        outputs,
                    )
                mode_selector.change(_switch_mode, [mode_selector, uncertain_only], outputs)
                uncertain_only.change(
                    lambda i, f, m: _render_at(store.navigate(i, 0, f, pool_ids=_resolve_pool(m)[0]), m),
                    nav_inputs,
                    outputs,
                )
                find_button.click(_find, [id_box, uncertain_only, mode_selector], outputs)
                id_box.submit(_find, [id_box, uncertain_only, mode_selector], outputs)
                btn_prev.click(
                    lambda i, f, m: _render_at(store.navigate(i, -1, f, pool_ids=_resolve_pool(m)[0]), m),
                    nav_inputs,
                    outputs,
                )
                btn_next.click(
                    lambda i, f, m: _render_at(store.navigate(i, 1, f, pool_ids=_resolve_pool(m)[0]), m),
                    nav_inputs,
                    outputs,
                )
                btn_undo.click(
                    lambda i, f, m: _render_at(store.navigate(store.undo(i), 0, f, pool_ids=_resolve_pool(m)[0]), m),
                    nav_inputs,
                    outputs,
                )

            with gr.Tab(eval_tab_label):
                gr.Markdown(eval_desc_md)
                btn_eval = gr.Button(eval_btn_label, variant="primary")
                eval_out = gr.JSON(label="Precision@K Report")

                def _run_eval():
                    if active_mode == "candidate":
                        return evaluate_candidate_precision(config_path=config_path, project_root=root)
                    return evaluate_development_precision(config_path=config_path, project_root=root)

                btn_eval.click(_run_eval, inputs=[], outputs=[eval_out])

            if active_mode == "candidate":
                ver_queue_path = resolve_path(root, config["paths"]["candidate_results_dir"]) / "verification_queue.json"
                if ver_queue_path.is_file():
                    ver_items = json.loads(ver_queue_path.read_text(encoding="utf-8"))
                    if ver_items:
                        id_to_store_idx = {r["image_id"]: i for i, r in enumerate(store.rows)}

                        def _ver_view(v_pos: int):
                            item = ver_items[v_pos]
                            s_idx = id_to_store_idx[item["image_id"]]
                            human_lbl = normalize_review_label(store.rows[s_idx])
                            confirmed_count = sum(
                                1 for it in ver_items
                                if normalize_review_label(store.rows[id_to_store_idx[it["image_id"]]]) != "pending"
                            )
                            reasons_str = ", ".join(item["verification_reasons"])
                            v_header = (
                                f"### Verification Item {v_pos + 1} / {len(ver_items)}  |  "
                                f"`image_id`: **{item['image_id']}** ({item['dataset_source']})  |  "
                                f"Human Review: **{human_lbl.upper()}**"
                            )
                            v_info = (
                                f"**AI Verification Progress:** `{confirmed_count} / {len(ver_items)}` confirmed into `candidate_review.csv`  \n"
                                f"**Flag Reason:** `{reasons_str}`  |  **AI Proposal:** **`{item['ai_relevance']}`** (`conf={item['confidence']}`, `{item['spatial_relationship']}`)  \n"
                                f"**Visual Evidence:** {item['visual_evidence']}  \n"
                                f"**Cross-Check Notes:** {item['review_notes']}"
                            )
                            img_path = str(root / item["relative_path"])
                            return v_pos, img_path, v_header, v_info, store.rows[s_idx].get("reviewer_notes", "")

                        def _first_pending_ver() -> int:
                            for pos, it in enumerate(ver_items):
                                if normalize_review_label(store.rows[id_to_store_idx[it["image_id"]]]) == "pending":
                                    return pos
                            return 0

                        with gr.Tab(f"3. Quick AI Verification ({len(ver_items)} Flagged + Sample)"):
                            gr.Markdown(
                                "Quickly inspect Uncertain, Cross-Check Disagreement, Low-Confidence, and Agreed 20% Sample images. "
                                "Click **Accept AI Proposal** or override with **Save Positive / Negative / Uncertain / Outside Scope** "
                                "to write your confirmed decision directly to `evaluation/private/candidate_review.csv` (no ranking scores or methods shown)."
                            )
                            init_v_pos = _first_pending_ver()
                            ver_state = gr.State(value=init_v_pos)
                            _, v_img0, v_hdr0, v_inf0, v_note0 = _ver_view(init_v_pos)
                            v_header_md = gr.Markdown(v_hdr0)
                            v_info_md = gr.Markdown(v_inf0)
                            v_image = gr.Image(value=v_img0, type="filepath", height=500, show_label=False)
                            with gr.Row():
                                v_btn_accept = gr.Button("✓ Accept AI Proposal", variant="primary")
                                v_btn_pos = gr.Button("Save Positive")
                                v_btn_neg = gr.Button("Save Negative")
                                v_btn_unc = gr.Button("Save Uncertain")
                                v_btn_out = gr.Button("Save Outside Scope", variant="stop")
                            with gr.Row():
                                v_btn_prev = gr.Button("← Prev Verification")
                                v_btn_next = gr.Button("Next Verification →")
                                v_btn_undo = gr.Button("Undo Verification Save")
                            v_notes = gr.Textbox(value=v_note0, label="User Verification Note (optional)", lines=2)
                            v_outputs = [ver_state, v_image, v_header_md, v_info_md, v_notes]

                            def _save_ver(judgment: str | None, v_pos: int, user_note: str):
                                item = ver_items[v_pos]
                                s_idx = id_to_store_idx[item["image_id"]]
                                if judgment is None:
                                    lbl_key = item["ai_relevance"].strip().lower().replace(" ", "_")
                                else:
                                    lbl_key = judgment
                                note_to_write = user_note.strip() or f"Verified from AI proposal ({item['ai_relevance']})"
                                store.apply_judgment(s_idx, lbl_key, note_to_write)
                                nxt = v_pos + 1 if v_pos + 1 < len(ver_items) else v_pos
                                return _ver_view(nxt)

                            def _undo_ver(v_pos: int):
                                if not store.history_stack:
                                    return _ver_view(v_pos)
                                undone_s_idx = store.undo(id_to_store_idx[ver_items[v_pos]["image_id"]])
                                undone_id = store.rows[undone_s_idx]["image_id"]
                                target_pos = next((i for i, it in enumerate(ver_items) if it["image_id"] == undone_id), v_pos)
                                return _ver_view(target_pos)

                            v_btn_accept.click(partial(_save_ver, None), [ver_state, v_notes], v_outputs)
                            v_btn_pos.click(partial(_save_ver, "positive"), [ver_state, v_notes], v_outputs)
                            v_btn_neg.click(partial(_save_ver, "negative"), [ver_state, v_notes], v_outputs)
                            v_btn_unc.click(partial(_save_ver, "uncertain"), [ver_state, v_notes], v_outputs)
                            v_btn_out.click(partial(_save_ver, "outside_scope"), [ver_state, v_notes], v_outputs)
                            v_btn_prev.click(lambda p: _ver_view(max(0, p - 1)), [ver_state], v_outputs)
                            v_btn_next.click(lambda p: _ver_view(min(len(ver_items) - 1, p + 1)), [ver_state], v_outputs)
                            v_btn_undo.click(_undo_ver, [ver_state], v_outputs)

    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Gradio Phase 4.2/4.4 human review tool.")
    parser.add_argument("--config", default="configs/search_locked.yaml")
    parser.add_argument("--mode", default=None, choices=["development", "candidate"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = build_gradio_app(config_path=args.config, mode=args.mode)
    app.launch(server_name=args.host, server_port=args.port, share=False, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
