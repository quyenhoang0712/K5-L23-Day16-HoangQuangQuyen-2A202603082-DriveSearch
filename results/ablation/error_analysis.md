# Phase 5 · Error analysis

Of the eight confirmed Negatives in V1’s Combined candidate Top-20, all eight have both a visible person and a visible car according to the review. For original V2, nine of the fifteen confirmed Negatives have a visible car only. These are two distinct ways a high-ranked result can fail the query “A person next to a car.” [Distribution figure](charts/07_negative_composition.png)

## Negative results in each candidate Top-20

Counts are placements in a particular method’s Combined Top-20, grouped by the official person/car presence fields. An image can count once for each method retrieving it. The Uncertain column is shown separately. There are zero Outside Scope or Pending placements in these slices.

| Method | Both visible, Negative | Car only, Negative | Person only, Negative | Total Negative | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Class | 8 | 0 | 0 | 8 | 0 |
| V2 CLIP | 6 | 9 | 0 | 15 | 2 |
| V3 Spatial | 7 | 0 | 0 | 7 | 1 |
| V4 Hybrid | 6 | 0 | 0 | 6 | 0 |
| Prompt 4 | 11 | 0 | 1 | 12 | 1 |
| Hybrid 1 | 5 | 0 | 0 | 5 | 0 |

These annotations support counting visible classes. They do not establish a frequency for occlusion, detection misses or a model confusing perspective across the pool. The cases below were chosen to show those distinctions. They cover four high-ranked Negatives, two unresolved retrievals and two confirmed Positives below rank 20. Ranks are one-based within the indicated split’s Combined ranking. [Case CSV with scores and image paths](error_analysis.csv)

## Reviewed examples

| Image, method and rank | Recorded label and evidence | Interpretation |
| --- | --- | --- |
| Candidate · Wikimedia · `wiki_88416071` · V3 #1 | **Negative.** A pedestrian crosses an open lane. Poles and signs partly obscure the background sidewalk. V3 examined 28 detected person/car pairs and assigned its best pair 1.00. | The maximally scored 2D pair is consistent with projected overlap. The evidence does not identify occlusion as the reason for the high score. |
| Candidate · Wikimedia · `wiki_133266521` · Prompt 4 #4 | **Negative.** A person is visible near the curb. The review records a tiny distant blue car. YOLO returned one person and zero cars. | The confirmed car’s presence and the absence of a car detection establish a detection miss at the locked threshold. Small scale is a possible explanation. Prompt 4 uses CLIP alone, so the detector miss cannot cause its rank. |
| Candidate · BDD100K · `a463a36f-d81ea37e` · V2 #1 | **Negative.** Windshield view of cars on a wet road. The reviewer recorded no visible person and YOLO returned six cars. | Original CLIP assigned its highest similarity to a traffic scene lacking one required class. A contribution from general driving context is plausible. The score alone cannot identify which pixels determined it. |
| Candidate · Wikimedia · `wiki_3825340` · Hybrid 1 #18 | **Negative.** Cyclists are on a path separated by fencing from background vehicles. Saved detections include four people, three cars and three bicycles. | Selecting a projected pair across the barrier could explain this score. The visual evidence supports separation in this specific scene. |
| Candidate · Wikimedia · `wiki_84540226` · V3 #18 | **Uncertain.** People, a barrier and a vehicle appear close in projection at a crossing. The review leaves adjacency unresolved. Spatial score 1.00. | Bounding boxes cannot resolve physical depth here. This entry contributes the 0.05 span of V3’s candidate P@20, [0.60, 0.65]. |
| Candidate · BDD100K · `a91b7555-00000770` · Prompt 4 #3 | **Uncertain.** The review describes a tiny, blurry figure near a distant intersection. YOLO returned eleven cars and zero people. | Size or blur could explain the missing detection. The adjacency decision stays open. This image accounts for the interval [0.40, 0.60] at Prompt 4’s Combined P@5. |
| Candidate · Wikimedia · `wiki_146431746` · V2 #62 | **Positive.** A helmeted scooter rider is alongside a car. The image falls outside original V2’s Top-20. | A rider can satisfy the query. The extent to which prompt wording affected this individual score is unknown. |
| Development · Wikimedia · `wiki_38359413` · V3 #25 | **Positive.** The review records an adjacent person and car. Saved detections have people, a bus and a truck, with zero cars. V3 score 0.00. | The scoring rule requires a detected person/car pair, which verifies the reason for the zero. The detector’s reason for missing the car is unresolved. |

The two local contact sheets pair the full frame, resized without cropping, with its ID, review decision, method, rank, observations and interpretation. They combine BDD100K and Wikimedia material with different distribution terms. The files stay in the Git-ignored local directory. [Sheet 1 local](contact_sheets/reviewed_cases_1.png) · [Sheet 2 local](contact_sheets/reviewed_cases_2.png)
