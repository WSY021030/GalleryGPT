# Attribute evidence study | Analysis plan

This is a prospective extension of a post-hoc pilot. Freeze this file, the question file, inventory and source code hashes before running the new images. The pilot was used to design word selection and the sensitivity analysis. The primary question is whether matched edits affect attribute words more than the remaining sentence, relative to two other edits.

## Sample

Use the original 31-file directory. Set aside the two prompt pilots 1300 and 1560. Report the seven previously inspected main paintings separately as development examples. Require the original eligibility rule there, including the prior exclusion of 1917 from the paired results. Of the other 22 files, keep 1596.jpg as the primary version because it has more pixels. Score 1596.png separately and substitute it for 1596.jpg in one sensitivity check. The shared identifier and similar composition make independence uncertain. The primary extension therefore has 21 candidate image IDs. The unit is an image ID, without a claim that every ID is a unique catalogued work. Do not replace failed cases.

## Inputs and spans

Keep the original four questions, first-sentence greedy decoding and six image conditions from the prior run. The three primary tasks in order are color with grayscale, texture with blur, and layout with 4 × 4 shuffling. Average the shuffles at seeds 17, 29 and 43. Mood is a separate descriptive comparison with no designated edit.

Record a single checkable subclaim per primary response using only the text and original image before inspecting extension scores. Preserve the original wording and mark a minimal span plus an expanded span. Select by meaning in reading order. Include every token of a selected word. Separate noncontiguous spans with a vertical bar. Never select a term by its score.

- Color uses the first identifiable subject or region with temperature or hue words. Select its temperature and hue, including compound hues. Also include directly attached brightness, saturation or intensity adjectives in the expanded set. Skip generic warm/cool contrasts with no named hue or anchor. A specific hue explicitly attributed to the whole palette is allowed.
- Texture uses the first visible stroke or surface descriptor including style adjectives. The expanded set includes other coordinated or immediately attached descriptors of the same marks, stopping before inferred effect or intent. For a named direction include the directional phrase. Do not infer actual movement or speed from a still painting.
- Layout uses the first relational predicate linking identifiable elements. Ignore attributive filler such as “The above water lilies”. Expand a multiword spatial expression through its final preposition, without adding the related nouns. Keep the same span for single-word predicates. Skip unanchored references such as “other elements” unless a later complete relation is available.
- Exclude missing, unclassifiable, truncated or unalignable answers and record reasons. Keep factual mistakes, ambiguous evidence, extra words or additional relations if the target is extractable. Keep every score available for audit. Apply the extension rubric independently of historical sentence eligibility.
- Provisional visual support notes are assistant judgments, never independent labels. They do not filter the numeric comparison. No human accuracy or correction claims will be made.

## Outcomes and robustness

For the same generated prefix, compute each token's log probability on the original minus that on each edit. Positive changes mean the edit made that token less likely. All means use nats per token. Let S, A and R be averages over the full sentence, selected words, and all remaining tokens respectively. For each measure X compute its matched edit value minus its average for the two other edits on the same sentence. Report the S contrast as the earlier baseline and the contrast of A minus R as the primary attribute statistic. This within-answer difference of differences is a diagnostic. The remaining text may contain other visual claims.

Average the three contrasts equally within a complete painting, then weight paintings equally. No pooling with the pilot or development set. Report all exclusions, per-task results, mean, median, positive count and leave-one-painting-out range. Compute a descriptive percentile interval by resampling complete paintings together with all their observations 10,000 times with seed 587. Interpret cautiously given one artist, recurring subjects and correlated prompts. Do not use tokens, seeds or tasks as independent sample units.

Repeat with expanded spans, an alternate 1596 input, and the first subtoken of each marked word as a segmentation check. Report raw opposite signs for S and A under the matched edit with no magnitude threshold. Include a magnitude check requiring both absolute changes to exceed 0.01. Show all single-task results on available claims as well as complete cases. Use the original sentence-only eligibility as a secondary replication. Preserve small or negative outcomes.
