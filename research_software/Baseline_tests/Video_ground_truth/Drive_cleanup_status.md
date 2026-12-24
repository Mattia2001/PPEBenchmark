# Google Drive cleanup status — 2026-11-10

User-approved target: `PPEBenchmark`, folder ID
`1KlqEs6vwezfXpdypvBCgpywwKklzOBWa`.

The folder contains 94 direct children: 19 MP4 files (3.82 GB), 67 ZIP files
(216 MB), and 8 subfolders. The subfolders were excluded from the proposed
deletion scope. All 13 definitive local ground-truth videos passed their
SHA-256 checks against `split_manifest_v1.csv`.

An empty destination subfolder, `Video_ground_truth_v1`, was created under
`PPEBenchmark` (ID `1aka-s0YHCYTlY0HlGkqoY4W6ZoVkJ0va`). The Drive connector
rejected the first 190 MB video before upload because it has a 100 MB limit.
The available in-app browser was not authenticated as Mattia, so no browser
upload occurred. **No Drive files were deleted and no local videos were
deleted.**

Two Drive videos had no local MP4 of the same byte length among the project
workspace and Downloads:

- `VID_20261103_154620944~2.mp4` (143,967,650 bytes)
- `2026_11_03_10-24_scenaA_allPPE_2-8m_andata.mp4` (246,545,387 bytes)

Seven distinct Drive ZIP byte lengths had no local ZIP match in the same
search roots; eight Drive objects are involved because one name is duplicated:

- `EXP_1793285787977_280c68b2.zip` (2,225,596 bytes)
- `EXP_1793284271012_80504046.zip` (1,522,150 bytes)
- `EXP_1793282696585_c6892cfd.zip` (2,357,465 bytes)
- `EXP_1793279917644_45a5f716.zip` (1,537,518 bytes)
- `EXP_1791791323784_20a0e646.zip` (81,163 bytes; two Drive copies)
- `Test_always_offload_hotspot_Samsung_yolo26s` (7,039 bytes)
- `Test_always_offload_VPN_Motorola_hotspot_Samsung_2` (57,961 bytes)

The byte-length check is not a cryptographic identity check. Preserve these
unmatched objects until their content or redundancy is resolved. Before
deleting any old Drive MP4/ZIP, upload the definitive 13 local videos via an
authenticated browser, verify the completed files and sizes in the destination
folder, and preserve all original local videos. The new Drive folder currently
contains no videos.
