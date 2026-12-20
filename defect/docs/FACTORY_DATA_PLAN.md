# Factory data acquisition and collection plan

## Target and constraints

Aim for 20,000+ images across multiple manufacturing settings only if partner access permits. This is a planning target, not a claim that data is secured. Actual defect prevalence may be low; never introduce defects or alter inspection decisions to meet a quota. A single well-documented pilot is the first milestone.

Seek naturally captured quality-inspection images and records first. If a partner approves new capture, run a parallel research station that does not control accept/reject decisions. Record camera, lens, distance, lighting, resolution, product/batch, and timestamp or approved period. Sample normal and rejected products over time so distribution and prevalence remain interpretable.

## Practical acquisition sequence

1. Contact local manufacturing associations and quality/manufacturing engineering leads; describe a bounded academic pilot, data handling, and expected effort.
2. Agree in writing on capture/transfer, research use, training, retention, publication, model-weight sharing, confidentiality, and deletion. Obtain institutional ethics/data governance review where applicable.
3. Pilot one product line: inventory existing images, estimate natural class balance and resolution, check for sensitive information, and agree on secure transfer/storage.
4. Create a capture protocol. Use a fixed camera/lighting geometry where possible; separately record variations rather than normalizing them away.
5. Maintain an immutable raw copy with checksums and access controls. Store a pseudonymous metadata table; keep any ID mapping separately as the partner directs.
6. Have quality staff confirm image-level outcomes and defect type. Annotate masks as binary PNGs; have a second reviewer inspect ambiguous masks and let a quality engineer adjudicate disagreements. Record confidence and provenance.
7. Split by physical product, production batch, and time before model development. Avoid near-duplicate leakage across splits.
8. Expand to further partners/sectors after the pilot demonstrates permission, label quality, and a secure process.

## Outreach targets

Approach associations and manufacturers as potential leads, not as confirmed data providers. Ask for the quality assurance manager, plant manager, manufacturing engineering team, or machine-vision lead. Request a short discovery meeting rather than unrestricted database access. Possible sectors include machining/automotive, metal processing, electronics, electrical equipment, plastics, and precision manufacturing.

## Mask and quality checks

- Mask dimensions must match the source image; values must be binary (0 background, 255 defect).
- Every defective test image should have a reviewed mask for pixel-level evaluation; report the coverage of annotations.
- Normal masks should be empty only when the image has been verified as normal.
- Do not publish proprietary images or upload them to public annotation/cloud tools without explicit permission.
- Track disagreement and adjudication; do not present model-assisted masks as ground truth without human review.

## Proposed pilot milestones

Weeks 1–2: introductions and partner discovery. Weeks 3–4: permissions and capture/transfer plan. Weeks 5–6: 500–1,000 image pilot if available, plus a carefully reviewed mask subset. Weeks 7 onward: expand only with partner approval and sustainable annotation capacity. Timelines are estimates and depend on approvals and actual defect occurrence.
