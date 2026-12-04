# Systematic failure-case review

## Scope and method

This is a post-hoc review of the saved robustness predictions for the official VizWiz validation split. It covers 4,319 examples for each of Frozen CLIP and CLIP+LoRA, with the same saved fixed threshold applied to clean images and three deterministic image corruptions. No model was rerun, retrained, or retuned.

The review separates two questions. First, did the answerability gate accept or abstain in line with the dataset's answerable/unanswerable label? Second, when an answerable question was accepted, did that answer receive any positive credit under the project's VQA-style score? A positive score can be partial credit; it does not necessarily mean a fully correct answer. A zero score means no matching support under this score.

## Aggregate results

False-accept rates use the number of ground-truth unanswerable examples in that condition as denominator. False-abstain rates use ground-truth answerable examples. The VQA score counts apply only to answerable examples that the gate accepted. Values are descriptive counts from this validation split.

| Model | Input condition | False accepts / unanswerable (rate) | False abstains / answerable (rate) | Accepted answerable: positive VQA score | Accepted answerable: zero VQA score | Mean VQA score on accepted answerable |
|---|---|---:|---:|---:|---:|---:|
| Frozen CLIP | clean | 486 / 1385 (35.1%) | 331 / 2934 (11.3%) | 720 | 1883 | 0.216 |
| Frozen CLIP | blur (radius 2) | 419 / 1385 (30.3%) | 429 / 2934 (14.6%) | 713 | 1792 | 0.223 |
| Frozen CLIP | brightness ×0.6 | 400 / 1385 (28.9%) | 452 / 2934 (15.4%) | 684 | 1798 | 0.214 |
| Frozen CLIP | rotation 10° | 431 / 1385 (31.1%) | 420 / 2934 (14.3%) | 721 | 1793 | 0.225 |
| CLIP + LoRA | clean | 569 / 1385 (41.1%) | 202 / 2934 (6.9%) | 876 | 1856 | 0.250 |
| CLIP + LoRA | blur (radius 2) | 507 / 1385 (36.6%) | 268 / 2934 (9.1%) | 866 | 1800 | 0.251 |
| CLIP + LoRA | brightness ×0.6 | 497 / 1385 (35.9%) | 241 / 2934 (8.2%) | 870 | 1823 | 0.248 |
| CLIP + LoRA | rotation 10° | 521 / 1385 (37.6%) | 247 / 2934 (8.4%) | 868 | 1819 | 0.249 |

### What stands out

- **Frozen CLIP:** on clean images, the gate falsely accepts 486 of 1385 unanswerable questions (35.1%) and falsely abstains on 331 of 2934 answerable questions (11.3%). Across the three corruptions, the unweighted mean of those condition-specific rates is 30.1% false acceptance and 14.8% false abstention.
- **CLIP + LoRA:** on clean images, the gate falsely accepts 569 of 1385 unanswerable questions (41.1%) and falsely abstains on 202 of 2934 answerable questions (6.9%). Across the three corruptions, the unweighted mean of those condition-specific rates is 36.7% false acceptance and 8.6% false abstention.
- Across all eight groups, zero-score answers remain common even after the gate accepts a question. This shows that answerability confidence and answer correctness are separate failure modes: the gate can make a reasonable accept/abstain decision while the answer head still produces an unsupported answer.
- These are repeated measurements on the same 4,319 images across conditions, not 34,552 independent examples. Corruption comparisons are descriptive and do not establish statistical significance or real-world prevalence.

## Systematically selected examples

For each of the eight model/input-condition groups, one example was selected from each eligible category: false acceptance, false abstention, an accepted answer with zero VQA-style score, and an accepted answer with positive VQA-style score as a comparison. Within each category, the selected item has an answerability probability closest to that category's median; ties are broken by image filename. This deterministic rule avoids choosing examples by how striking their text looks. The categories cover the whole validation set in the summary table; these examples illustrate the categories but are not additional estimates of their frequency.

| Model / input | Category | Image | Question | Emitted output | p(answerable) / threshold | VQA score | Common human references |
|---|---|---|---|---|---:|---:|---|
| Frozen CLIP / clean | false_acceptance (n=486) | `VizWiz_val_00000073.jpg` | Can you tell me what this screen says? | nothing | 0.769 / 0.56 | 0.00 | unanswerable (7/10); image too far away to read (1/10); loading screen (1/10) |
| Frozen CLIP / clean | false_abstention (n=331) | `VizWiz_val_00001767.jpg` | in this box | unanswerable | 0.380 / 0.56 | 0.00 | cross (7/10); cross ornament (1/10); decorative cross (1/10) |
| Frozen CLIP / clean | accepted_answer_zero_vqa (n=1883) | `VizWiz_val_00004215.jpg` | What is this? | blue | 0.937 / 0.56 | 0.00 | sock (5/10); unanswerable (2/10); i do no (1/10) |
| Frozen CLIP / clean | accepted_answer_positive_vqa (n=720) | `VizWiz_val_00003899.jpg` | Is this a cable? | yes | 0.962 / 0.56 | 1.00 | no (5/10); yes (4/10); no keyboard (1/10) |
| Frozen CLIP / blur (radius 2) | false_acceptance (n=419) | `VizWiz_val_00000742.jpg` | What is this? What was the answer that you got? | computer screen | 0.765 / 0.56 | 0.00 | unanswerable (6/10); computer (1/10); log on screen (1/10) |
| Frozen CLIP / blur (radius 2) | false_abstention (n=429) | `VizWiz_val_00002183.jpg` | What is this item that the camera is pointing at? If you can see the item them please tell me what it says or what you see in the picture. And don't | unanswerable | 0.369 / 0.56 | 0.90 | wall (4/10); unanswerable (3/10); ceiling (1/10) |
| Frozen CLIP / blur (radius 2) | accepted_answer_zero_vqa (n=1792) | `VizWiz_val_00000112.jpg` | Please describe this page. Thank you. | no | 0.921 / 0.56 | 0.00 | ad (1/10); ad for sporting goods store (1/10); camping supplies (1/10) |
| Frozen CLIP / blur (radius 2) | accepted_answer_positive_vqa (n=713) | `VizWiz_val_00002507.jpg` | What color is this? | white | 0.956 / 0.56 | 0.30 | unanswerable (2/10); yellow red white (2/10); white (1/10) |
| Frozen CLIP / brightness ×0.6 | false_acceptance (n=400) | `VizWiz_val_00000943.jpg` | Yes, I know this may not be possible, but I'd like a description of the chart that is in this image if that description is possible. Thank you. | no | 0.757 / 0.56 | 0.00 | unanswerable (5/10); 2 big spikes followed by 2 very small spikes (1/10); data graph (1/10) |
| Frozen CLIP / brightness ×0.6 | false_abstention (n=452) | `VizWiz_val_00000919.jpg` | It is a box. | unanswerable | 0.377 / 0.56 | 0.90 | no (6/10); unanswerable (3/10); yes (1/10) |
| Frozen CLIP / brightness ×0.6 | accepted_answer_zero_vqa (n=1798) | `VizWiz_val_00002822.jpg` | What kind of Mr Clean is this? | yes | 0.923 / 0.56 | 0.00 | magic eraser (9/10); magic eraser 2 pack (1/10) |
| Frozen CLIP / brightness ×0.6 | accepted_answer_positive_vqa (n=684) | `VizWiz_val_00000496.jpg` | What's this? | laptop | 0.951 / 0.56 | 0.30 | computer screen (2/10); unanswerable (2/10); computer screen showing access apple (1/10) |
| Frozen CLIP / rotation 10° | false_acceptance (n=431) | `VizWiz_val_00000337.jpg` | What does it say on the computer screen? | nothing | 0.763 / 0.56 | 0.30 | unanswerable (8/10); light (1/10); nothing (1/10) |
| Frozen CLIP / rotation 10° | false_abstention (n=420) | `VizWiz_val_00000822.jpg` | is there anything on the screen that has to do with windows 8 install? | unanswerable | 0.389 / 0.56 | 1.00 | unanswerable (4/10); yes (4/10); no (2/10) |
| Frozen CLIP / rotation 10° | accepted_answer_zero_vqa (n=1793) | `VizWiz_val_00001717.jpg` | What does this shirt say? | plaid | 0.927 / 0.56 | 0.00 | ny (9/10); unanswerable (1/10) |
| Frozen CLIP / rotation 10° | accepted_answer_positive_vqa (n=721) | `VizWiz_val_00003467.jpg` | What is the flavor of this bag of noodles? | chicken | 0.957 / 0.56 | 0.60 | creamy chicken (8/10); chicken (2/10) |
| CLIP + LoRA / clean | false_acceptance (n=569) | `VizWiz_val_00001399.jpg` | What kind of soda is this, please? | pepsi | 0.519 / 0.24 | 0.00 | unanswerable (9/10); not sure (1/10) |
| CLIP + LoRA / clean | false_abstention (n=202) | `VizWiz_val_00002066.jpg` | Just checking what this is.  | unanswerable | 0.127 / 0.24 | 0.00 | bottle wine (4/10); wine (4/10); wine bottle (1/10) |
| CLIP + LoRA / clean | accepted_answer_zero_vqa (n=1856) | `VizWiz_val_00002443.jpg` | What is this? | green beans | 0.926 / 0.24 | 0.00 | deep conditioner (3/10); conditioner (1/10); fortifying deep conditioner (1/10) |
| CLIP + LoRA / clean | accepted_answer_positive_vqa (n=876) | `VizWiz_val_00001319.jpg` | Can you tell what this item is? | no | 0.966 / 0.24 | 0.30 | garden retreat (3/10); book (1/10); garden retreat by chime harmony (1/10) |
| CLIP + LoRA / blur (radius 2) | false_acceptance (n=507) | `VizWiz_val_00002416.jpg` | Can you tell me what this little sticker says, everything on it. Thank you. | no | 0.508 / 0.24 | 0.00 | unanswerable (9/10); price (1/10) |
| CLIP + LoRA / blur (radius 2) | false_abstention (n=268) | `VizWiz_val_00000681.jpg` | What is this? | unanswerable | 0.114 / 0.24 | 0.30 | mail (4/10); envelope (1/10); letter (1/10) |
| CLIP + LoRA / blur (radius 2) | accepted_answer_zero_vqa (n=1800) | `VizWiz_val_00001262.jpg` | Can you tell me what kind of cereal this is please? | chocolate | 0.914 / 0.24 | 0.00 | unanswerable (5/10); butter (1/10); peanut butter (1/10) |
| CLIP + LoRA / blur (radius 2) | accepted_answer_positive_vqa (n=866) | `VizWiz_val_00002739.jpg` | What's the temperature set at? | 75 | 0.961 / 0.24 | 1.00 | 75 (9/10); 76 (1/10) |
| CLIP + LoRA / brightness ×0.6 | false_acceptance (n=497) | `VizWiz_val_00003910.jpg` | What flavor of coffee is this? | white | 0.501 / 0.24 | 0.00 | unanswerable (9/10); not sure (1/10) |
| CLIP + LoRA / brightness ×0.6 | false_abstention (n=241) | `VizWiz_val_00003865.jpg` | What page number is this? | unanswerable | 0.121 / 0.24 | 0.30 | 2 (9/10); unanswerable (1/10) |
| CLIP + LoRA / brightness ×0.6 | accepted_answer_zero_vqa (n=1823) | `VizWiz_val_00001820.jpg` | Who are the wrestlers in on this DVD? | yes | 0.911 / 0.24 | 0.00 | woody piper terry funk (3/10); roddy piper terry funk (2/10); bobby piper terry funk (1/10) |
| CLIP + LoRA / brightness ×0.6 | accepted_answer_positive_vqa (n=870) | `VizWiz_val_00000389.jpg` | What was that? | tv | 0.958 / 0.24 | 0.30 | unanswerable (4/10); emergency alert system (3/10); program (1/10) |
| CLIP + LoRA / rotation 10° | false_acceptance (n=521) | `VizWiz_val_00002719.jpg` | Hi what kind of chips are these? Thank you. | no | 0.512 / 0.24 | 0.00 | unanswerable (5/10); bugles (4/10); red (1/10) |
| CLIP + LoRA / rotation 10° | false_abstention (n=247) | `VizWiz_val_00001260.jpg` | I forgot to ask whether I have to punch holes in the top or I have to tear the top on this frozen dinner for conventional instructions. Thanks. | unanswerable | 0.133 / 0.24 | 1.00 | unanswerable (4/10); tear (2/10); no (1/10) |
| CLIP + LoRA / rotation 10° | accepted_answer_zero_vqa (n=1819) | `VizWiz_val_00003077.jpg` | What is this? | cigarettes | 0.916 / 0.24 | 0.00 | unanswerable (4/10); thermostat (2/10); timer (2/10) |
| CLIP + LoRA / rotation 10° | accepted_answer_positive_vqa (n=868) | `VizWiz_val_00002291.jpg` | What color is this shirt? | red | 0.966 / 0.24 | 1.00 | red (8/10); blue (1/10); ergtetr (1/10) |

The CSV keeps all ten reference answers for each selected item. The examples below were selected by a fixed rule; they illustrate, but do not estimate, the frequency of each failure.

## Visual review of eight clean-input examples

I inspected the original clean validation photos for the four clean-input categories for each model. The notes combine what is visibly present with the question, prediction, and human references. They are plausible case-level explanations, not proof of the model's internal cause.

| Model | Image / category | Question | Prediction | Human references (common) | What the photo shows | Case-level interpretation |
|---|---|---|---|---|---|---|
| Frozen CLIP | `VizWiz_val_00000073.jpg` / false_acceptance | Can you tell me what this screen says? | nothing | unanswerable (7/10); image too far away to read (1/10); loading screen (1/10) | The monitor is photographed at an angle in a very dark room; the Windows repair text is tiny and difficult to read. | The screen contains real text, but its distance, rotation, and low light make OCR-like reading hard. The answer “nothing” is unsupported, while the high answerability confidence shows the gate did not recognize that difficulty. |
| Frozen CLIP | `VizWiz_val_00001767.jpg` / false_abstention | in this box | unanswerable | cross (7/10); cross ornament (1/10); decorative cross (1/10) | The box contents are photographed with noticeable motion blur; a small pale patterned ornament is visible but not sharply resolved. | The answer “unanswerable” is a plausible conservative response to the poor framing, although most annotators identify a cross ornament. This is a close visual-recognition/abstention boundary case. |
| Frozen CLIP | `VizWiz_val_00004215.jpg` / accepted_answer_zero_vqa | What is this? | blue | sock (5/10); unanswerable (2/10); i do no (1/10) | A knitted blue-and-green fabric item fills the frame; it appears sock-like, though the crop hides its full shape. | The model reports a visible color rather than the requested object category. This suggests the image representation supports a salient attribute but the answer head misses the task’s object-level intent. |
| Frozen CLIP | `VizWiz_val_00003899.jpg` / accepted_answer_positive_vqa | Is this a cable? | yes | no (5/10); yes (4/10); no keyboard (1/10) | A keyboard and desk setup are visible below a monitor, with a light-colored cable crossing the scene; the target of “this” is not clearly pointed out. | Human answers are split on whether the referenced object is a cable. The image/question grounding is ambiguous, so the model’s “yes” is not a clean success or a clear visual error. |
| CLIP + LoRA | `VizWiz_val_00001399.jpg` / false_acceptance | What kind of soda is this, please? | pepsi | unanswerable (9/10); not sure (1/10) | The photo is an extremely close, blurry view of the back/side of a bottle label; no readable Pepsi branding or front logo is visible. | “Pepsi” is a specific brand guess without supporting visible evidence. The unanswerable references and label-focused, blurred framing support overconfident guessing on insufficient evidence. |
| CLIP + LoRA | `VizWiz_val_00002066.jpg` / false_abstention | Just checking what this is.  | unanswerable | bottle wine (4/10); wine (4/10); wine bottle (1/10) | A wine bottle is prominent in the room, but the image is motion-blurred and the label is not legible. | The broad object category remains recognizable despite blur, and most annotators say wine/bottle. Abstaining here is a false abstention: the gate appears too cautious for a coarse object-identification question. |
| CLIP + LoRA | `VizWiz_val_00002443.jpg` / accepted_answer_zero_vqa | What is this? | green beans | deep conditioner (3/10); conditioner (1/10); fortifying deep conditioner (1/10) | A green Garnier Fructis tub is close to the camera; “fortifying deep conditioner” and “sleek & shine” are visible on its label. | “Green beans” conflicts with clear product text and the visible container. This is a strong answer-head recognition error rather than an image that is obviously unreadable; the high gate confidence is not evidence that the answer is correct. |
| CLIP + LoRA | `VizWiz_val_00001319.jpg` / accepted_answer_positive_vqa | Can you tell what this item is? | no | garden retreat (3/10); book (1/10); garden retreat by chime harmony (1/10) | A package labeled “Garden Retreat / Chime-Harmony” is close to the camera; the label is somewhat soft, and the pictured product is only partly visible. | References include wind chime and product-name descriptions, while the model says “no.” A positive VQA score of 0.30 reflects limited reference overlap, not a semantically correct identification; wording and partial visibility complicate the case. |

## Paired examples

The six examples below were already selected by the robustness analysis: for each model and corruption, they are the upper-middle probability-drop case among images accepted when clean and abstained on after corruption. This selection makes them useful for illustrating a threshold transition, but not for estimating how frequent a failure type is. The VQA score shown belongs to the emitted prediction in each condition.
The emitted output is the answer after the answerability gate. The candidate in brackets is the answer head's raw candidate before the gate. The listed VQA score is for the emitted output (including the literal `unanswerable` response when the gate abstains).

| Model / corruption | Question | Ground truth | Clean emitted output [candidate] (VQA) | Corrupted emitted output [candidate] (VQA) | Gate outcome after corruption |
|---|---|---|---|---|---|
| Frozen CLIP / blur (radius 2) | What is in this box | unanswerable | no [no] (0.30) | unanswerable [no] (1.00) | correct abstention; p(answerable) 0.463, threshold 0.56 |
| Frozen CLIP / brightness ×0.6 | Is the label showing? And what is in this bottle? | unanswerable | lotion [lotion] (0.00) | unanswerable [lotion] (1.00) | correct abstention; p(answerable) 0.536, threshold 0.56 |
| Frozen CLIP / rotation 10° | Can you tell me what this medicine is please? | answerable | vitamins [vitamins] (0.00) | unanswerable [vitamins] (0.60) | false abstention; p(answerable) 0.373, threshold 0.56 |
| CLIP + LoRA / blur (radius 2) | Can you tell me what this message says on my computer screen? | answerable | startup repair [startup repair] (0.30) | unanswerable [startup repair] (0.60) | false abstention; p(answerable) 0.239, threshold 0.24 |
| CLIP + LoRA / brightness ×0.6 | What is this? | unanswerable | can [can] (0.00) | unanswerable [can] (1.00) | correct abstention; p(answerable) 0.197, threshold 0.24 |
| CLIP + LoRA / rotation 10° | When does this expire? | unanswerable | no [no] (0.00) | unanswerable [no] (1.00) | correct abstention; p(answerable) 0.183, threshold 0.24 |

The cases show both sides of the gate tradeoff: in some unanswerable cases, corruption moves the probability below threshold and the abstention matches the dataset label; in answerable cases, the same behavior is a false abstention. Reference answers can disagree, so the label and the human-written references are shown as distinct evidence.

### What the paired photos suggest

The clean and transformed views below were recreated from the original photos using the exact Pillow operations recorded in the robustness protocol (Gaussian blur radius 2, brightness multiplier 0.6, or 10° rotation on a fixed-size canvas with gray fill). These are visual illustrations of the protocol, not saved model inputs or new model runs. The interpretations describe these six cases only.

| Image / corruption | Visible evidence and change | Case-level interpretation |
|---|---|---|
| `VizWiz_val_00001885.jpg` / blur (radius 2) | The narrow package of Nana’s Cherry Cobbler is centered on the table; the product name is readable, though glare obscures part of the upper text. Radius-2 blur slightly softens the same scene but does not hide the name. | The image and references make this ambiguous: most annotators say unanswerable, while others identify the box contents. The gate changes from “no” to abstention on a subtle blur; this is a correct label-level abstention, but the photo alone does not show that blur made the answer impossible. Gate margin changes from +0.057 to -0.097 (threshold 0.56). |
| `VizWiz_val_00004090.jpg` / brightness ×0.6 | A close-up supplement bottle shows a visible “Supplement Facts” panel and dosage text. At 0.6 brightness it is darker, but the panel remains visible; the product’s exact identity is not clear from the shown face. | The clean candidate “lotion” is unsupported and the question asks two things, one of which is unclear. Darkening moves the gate from a false acceptance to a correct abstention, consistent with reduced visual signal but not proof of a specific cause. Gate margin changes from +0.124 to -0.024 (threshold 0.56). |
| `VizWiz_val_00000001.jpg` / rotation 10° | A small bottle is held toward the camera; the front label visibly says “Night Time.” The 10° rotation leaves the label visible while tilting the image and adding gray corner fill. | The candidate “vitamins” conflicts with the label and the majority references (“night time”). Rotation causes a large confidence drop and a false abstention even though the key evidence remains visible; this looks like gate sensitivity to the transform on this sample. Gate margin changes from +0.016 to -0.187 (threshold 0.56). |
| `VizWiz_val_00000411.jpg` / blur (radius 2) | The monitor shows a Windows recovery screen with “Startup Repair” visible, while the smaller diagnostic text is hard to read. Radius-2 blur slightly softens the screen text but leaves the heading legible. | The raw candidate remains “startup repair,” supported by the visible heading and some references, but the gate changes to abstention. Its perturbed probability (0.23938) is just below the 0.24 threshold, so this is a borderline threshold crossing and a false abstention rather than clear evidence that blur erased the answer. Gate margin changes from +0.134 to -0.001 (threshold 0.24). |
| `VizWiz_val_00003861.jpg` / brightness ×0.6 | The original is already an extreme, out-of-focus close-up of blue packaging with a yellow band; no product name or clear object outline can be read. Darkening further reduces contrast without revealing new identifying information. | The raw candidate “can” is unsupported by nine of ten unanswerable references. The gate changes from false acceptance to correct abstention; this is consistent with the image being hard to identify, though the original photo itself already shows that limitation. Gate margin changes from +0.064 to -0.043 (threshold 0.24). |
| `VizWiz_val_00004080.jpg` / rotation 10° | The photo is a close-up of meat packaging with plastic wrap and a green “No Nitrates” sticker; no expiration date is clearly visible. The 10° rotation tilts the scene and introduces gray triangular corners, but does not reveal a date. | The raw candidate “no” does not answer when the product expires. The gate abstains on both visually weak evidence and a question that requires a date not apparent in the photo; this matches the mostly unanswerable references. The rotation accompanies the transition, but the photo does not establish that rotation alone caused it. Gate margin changes from +0.109 to -0.057 (threshold 0.24). |

## Limitations and next step

- Visual notes cover eight clean examples and these six paired transitions. They cannot establish the cause or prevalence of failures across all 4,319 images, nor measure robustness to natural image degradation beyond these fixed synthetic corruptions.
- The emitted-answer VQA-style scores in all eight conditions were independently cross-checked against the released VizWiz API scorer; the per-example scores matched exactly. The review remains a descriptive analysis of this validation set, not a leaderboard evaluation.
- The paired cases show that threshold crossings can arise from small confidence changes, and do not by themselves prove that a corruption made the task visually impossible. Next, continue the reproducibility audit and verify the reported evaluation pipeline and saved artifacts.

## Artifacts

- [`outputs/failure_summary.csv`](outputs/failure_summary.csv): counts, denominators, rates, and answer-score summaries for all eight model/condition groups.
- [`outputs/paired_failure_examples.csv`](outputs/paired_failure_examples.csv): the six linked examples with references and clean/corrupted outputs.
- [`outputs/systematic_failure_examples.csv`](outputs/systematic_failure_examples.csv): one deterministically selected example for each failure/answer-quality category in every model/condition group, including all ten references.
- [`outputs/visual_case_notes.csv`](outputs/visual_case_notes.csv): human-authored visual observations and case-level interpretations for the eight inspected clean photos.
- [`outputs/paired_visual_case_notes.csv`](outputs/paired_visual_case_notes.csv): human-authored visual observations and case-level interpretations for the six inspected clean/corrupted pairs.
- [`notebooks/13_systematic_failure_review.py`](../../notebooks/13_systematic_failure_review.py): post-processing script that regenerates this report and its CSVs from saved predictions and `data/Annotations/val.json`.
