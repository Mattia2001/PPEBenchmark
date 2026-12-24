# Source audits

Each directory owns the download inventory, annotation audit, visual samples
and cross-dataset duplicate analysis for one public source. Audits are performed
on CPU and must not modify the established SH17 or Pictor-PPE reference data.

Initial order:

1. `construction_ppe`;
2. `ppe_detection_huggingface`;
3. `chv`;
4. candidates promoted from `secondary_candidates` only when useful.
