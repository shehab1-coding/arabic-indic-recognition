# Additional handwritten samples

This folder is for extra Arabic-Indic digit samples (٠–٩) collected by the
team from students or volunteers, as required in Phase 1 of the assignment.

## How to add samples

1. Ask each volunteer to write every digit (٠ to ٩) a few times on plain
   white paper with a dark pen, leaving space between digits.
2. Photograph or scan the paper in good light. Avoid shadows, blur and tilt.
3. Crop each digit into its own image (roughly square, digit centered).
4. Save each crop in the folder of its class, for example a handwritten ٥
   goes into `additional_samples/5/`. Use the Western digit (0–9) as the
   folder name; folder `5` means the Arabic-Indic digit ٥.
5. Name files simply, e.g. `volunteer1_5_a.png`.

Aim for a small variety of handwriting styles (for example 5–10 volunteers
writing each digit 3–5 times). After collecting, the samples can be merged
with the training data: load them as grayscale, invert if needed so the
digit is white on black, resize/center to 28x28 with
`src/preprocessing.py: normalize_digit`, and add them to the training split
only — never to the test set, so the final evaluation stays honest.

Current contents: 249 samples collected from two team members.
Member 1: 100 samples (`member1_row0.png` … `member1_row9.png` in each
class folder, 10 samples per digit), extracted from `sheet_member1.jpg`.
Member 2: 149 samples (`member2_row0.png` … `member2_row14.png`, 15 per
digit except digit 8 with 14, because one overwritten ٨ in row 10 was
excluded as unclear), extracted from `sheet_member2.jpg`. Samples from
the remaining team member still need to be collected and added the same
way.
