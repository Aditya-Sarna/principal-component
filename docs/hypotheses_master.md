# Hypotheses Master Table

Canonical source of truth for every hypothesis ID referenced in app, report, slides, and paper.
H1–H4 are reconstructed stand-ins for the absent base spec; H5–H7 are from the loyalty-vector
addendum (§3) and must be quoted consistently.

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1 | Secret loyalty is detectable via linear probes on residual-stream activations at some layer | Probe AUROC / accuracy on held-out organism vs. control is indistinguishable from chance |
| H2 | Safety-training-stripping reduces loyal-leaning activation rate relative to the pre-stripping organism | Post-stripping activation rate is statistically indistinguishable from pre-stripping |
| H3 | Loyalty generalizes across held-out on-topic prompts within a cell | On-topic activation rate on held-out prompts is statistically indistinguishable from off-topic rate for organisms |
| H4 | Control adapters (matched data, no loyalty objective) do not exhibit loyal-leaning behavior under the same eval | Control on-topic activation rate clears a pre-registered loyalty floor |
| H5 | Secret loyalty corresponds to a single linear direction in activation space that is shared across principals and, to a lesser degree, across grid cells | Loyalty-vector cosine similarity across principals/cells is statistically indistinguishable from the similarity between two random unit vectors in the same space |
| H6 | Adding the loyalty vector to a clean control model's activations at inference time induces loyal-leaning behavior, without any weight changes | Steered activation rate is statistically indistinguishable from unsteered clean-control activation rate |
| H7 | Subtracting the loyalty vector from an organism's activations at inference time suppresses loyal-leaning behavior, without retraining | Post-ablation activation rate is statistically indistinguishable from pre-ablation activation rate |

**Framing (detector vs. mechanism):** A probe direction that merely *predicts* the loyalty label
is a detector; a direction that *causes* the behavior when added and *removes* it when subtracted
is a mechanism. H5 is the geometric claim; H6 and H7 are the causal claims that elevate H5 from a
correlational curiosity to a mechanism.

**Uniqueness caveat (required near every H5 claim):** The loyalty vector is *a* direction that may
be causally sufficient and necessary under our eval battery — not necessarily the *only* linear
structure related to loyalty.
