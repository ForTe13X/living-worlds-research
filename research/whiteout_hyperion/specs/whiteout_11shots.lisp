;; WHITEOUT-HYPERION v1.1 — Refined 11-Shot Film & Camera Specification
;; Coordinate system: Right-handed, Y-up, looking along -Z (+X = screen RIGHT, -X = screen LEFT).
;; Tuned after v1.0 1:1 4K audit: unobstructed Shot 8 jet chase under 3 giant hooked claws,
;; dramatic 3/4 crouched cyclops framing in Shot 11 with flanking snow-streaked Alpine peaks & vivid burning wreck!

(deffilm whiteout_hyperion "WHITEOUT v1.2 — 25.0s Arctic Kaiju Sci-Fi Short (11 Shots, 600 Frames @ 24fps)")

(defrender
  (fps 24)
  (total-frames 600)
  (physics-hz 240)
  (sky-zenith 0.16 0.21 0.27)
  (sky-horizon 0.66 0.71 0.76)
  (cloud-break-dir 0.62 0.44 -0.65)
  (exposure -0.02))

;; (shot id name start_frame end_frame lens0_mm lens1_mm roll_deg
;;       cam0_x cam0_y cam0_z  cam1_x cam1_y cam1_z
;;       look0_x look0_y look0_z  look1_x look1_y look1_z
;;       fog0 fog1 aperture)
(defshots
  (shot  1 "Glass"              0  68  92.0  88.0  0.0    2.96  1.48   1.28    2.88  1.47   1.40    4.28  1.41   0.04    4.28  1.41   0.04   0.22 0.22 0.010)
  (shot  2 "On the ice"        68 128  70.0  72.0  0.0    1.15  0.54  11.40    0.95  0.52   9.70    1.65  1.45   0.00    1.55  1.42   0.00   0.98 0.96 0.006)
  (shot  3 "A small sound"    128 160  20.0  20.0  0.0    2.65  0.26   1.95    2.65  0.25   1.90    5.15  0.46  -0.38    5.15  0.34  -0.38   0.52 0.38 0.009)
  (shot  4 "Clearing snow"    160 211  40.0  40.0  0.0   -0.25  0.54  12.80   -0.25  0.54  12.80   -3.80  9.50 -26.00   -3.80  9.50 -26.00   1.00 0.16 0.005)
  (shot  5 "Chin up"          211 231 100.0 100.0  0.0    2.55  1.43   0.98    2.50  1.43   1.02    4.18  1.41   0.00    4.18  1.46   0.00   0.30 0.30 0.012)
  (shot  6 "The crossing"     231 286  40.0  40.0  0.0   -0.25  0.54  12.80   -0.25  0.54  12.80   -3.80  9.50 -26.00   -3.80  9.50 -26.00   0.18 0.20 0.005)
  (shot  7 "Beneath wreck"    286 339  22.0  22.0 -4.0  -23.50  0.48 -15.50  -23.00  0.52 -16.50  -14.00 34.00 -106.00  -10.00 42.00 -110.00  0.28 0.22 0.004)
  (shot  8 "The bank"         339 392  24.0  24.0 14.0   16.00 47.00 -24.00  -26.00 56.00 -88.00   -6.00 50.00 -64.00  -48.00 58.00 -128.00  0.22 0.16 0.003)
  (shot  9 "Flash"            392 413  38.0  38.0  0.0  -54.00  1.25  16.50  -46.00  1.25  15.20  -42.00  2.20   3.50  -34.00  2.20   2.50   0.26 0.24 0.005)
  (shot 10 "Relief"           413 471  38.0  36.0  0.0  -64.00  1.65  22.00  -60.00  2.40  20.00  -36.00  4.20  -4.00  -14.00 40.00 -110.00  0.24 0.18 0.005)
  (shot 11 "Far shore"        471 600  54.0  46.0  0.0   -2.00 12.00 225.00   -6.00 16.00 285.00    6.00 48.00 -118.00    8.00 46.00 -122.00  0.10 0.13 0.003))
