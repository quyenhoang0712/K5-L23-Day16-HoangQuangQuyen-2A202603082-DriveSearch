# Visual Relevance Annotation Guideline — Day16-DriveSearch

## 1. Purpose & Target Scenario
This guideline defines the visual annotation rules for evaluating the target rare situation on the **40 development images** (`evaluation/development_review.csv`):

- **English query:** `"A person next to a car"`
- **Vietnamese query (mapped explicitly):** `"Người ở cạnh ô tô"`

All annotations must be made **purely by visual inspection of the static 2D image**, completely independent of algorithm rankings, CLIP similarity scores, or YOLO bounding boxes.

---

## 2. Visual Criteria for `visual_person_next_to_car`

### Label `1` — Relevant (Positive)
Assign `1` when **all** of the following visual criteria hold in the image:
1. At least one real human (`person`) and at least one real automobile (`car`, sedan/SUV/van/hatchback/taxi) are visibly present.
2. The person and the car appear visually adjacent / side-by-side in the image frame (e.g., standing beside a car door/hood/trunk, walking immediately alongside a car, leaning against a car, or loading/unloading right next to a car) without large intervening background objects separating them.

### Label `0` — Not Relevant (Negative)
Assign `0` when **any** of the following hold:
1. No person is visible, or no car is visible (e.g., only a bus, truck, motorcycle, or bicycle is present).
2. A person and a car are both present, but are visually separated in different parts of the scene (e.g., pedestrian on a distant sidewalk across the road from a car, or person in foreground while cars are tiny distant background traffic).
3. A person is fully inside/driving a car with no external person beside a car (unless another person is visibly next to the car).
4. Depictions on billboards, posters, reflections, or toy/miniature vehicles rather than real people/cars.

### Label `-1` — Uncertain / Ambiguous
Assign `-1` only if severe occlusion, blur, or cropping makes it genuinely impossible to judge visual adjacency, and document the reason in `reviewer_notes`.

---

### Outside Scope

Choose Outside Scope for a scene outside the traffic setting. A traffic scene without an adjacent person and car is Negative. The app records Outside Scope separately with `edge_case_type=outside_scope`. It occupies its original rank, counts zero positives and stays in the denominator K. For Uncertain in Top-K, report confirmed positives / K and (confirmed positives + Uncertain) / K as bounds. Official precision stays unavailable until those decisions are resolved.

## 3. Strict Non-Inference Rules (Static 2D Image Constraints)
When annotating static 2D photographs:
- **Do NOT infer physical 3D metric distance** (e.g., do not guess whether two objects are "1.2 meters apart" vs "4 meters apart" when depth is ambiguous).
- **Do NOT infer motion** (e.g., do not label a car as "moving" or "stopped" unless visually indisputable; motion is not part of the relevance criterion).
- **Do NOT infer parking/legal state** (e.g., do not infer whether a vehicle is "parked", "waiting", or "illegally stopped").
- **Do NOT judge based on algorithm outputs** — `evaluation/development_review.csv` intentionally omits V1/V2/V3/V4 scores and ranks.

---

## 4. Instructions for Completing `evaluation/development_review.csv`
Open `evaluation/development_review.csv` and for each row (`review_order` 1..40):
1. Open the image at `relative_path` (`data/development/images/<file_name>`).
2. Fill in:
   - `visual_person_present`: `1` (yes) or `0` (no)
   - `visual_car_present`: `1` (yes) or `0` (no)
   - `visual_person_next_to_car`: `1` (relevant), `0` (not relevant), or `-1` (uncertain)
   - `edge_case_type`: e.g. `none`, `occlusion`, `crowded_scene`, `distant_background`, `inside_vehicle`, `non_car_vehicle`
   - `reviewer_notes`: short free-text note if helpful
   - `review_status`: update from `PENDING_USER_REVIEW` to `REVIEWED`
3. Do **not** alter `image_id`, `file_name`, or `relative_path`.
4. After completing the development review and locking parameters in `configs/search.yaml` (`parameters_locked: true`), run candidate ranking in a subsequent step.
