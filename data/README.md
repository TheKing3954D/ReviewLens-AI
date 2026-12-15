# Local data access

Obtain the Yelp Open Dataset through Yelp under terms covering the intended use. The original archive is local and read-only. Keep it outside Git. A new release may fail the frozen provenance checks.

The original profile counted 6,990,280 reviews. Restaurant linkage kept 4,724,471. Exact duplicate groups with conflicts, cross-business overlap or short text were quarantined under the original policy. Language was annotated without exclusion. Whole businesses were assigned toward 70/15/15 with seeded tie breaking. Only development manifests may supply training and validation. Keep the final test partition sealed.

Do not upload examples, row identifiers, master tables, split manifests, annotation stores or review-bearing exports. Use the authored inputs in reports/results/task13b for demonstrations. See [reproduction](../docs/reproducibility.md).
