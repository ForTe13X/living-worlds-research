;; AFTERLIGHT-HYPERION — Scene 2 (Zero Code Changes!)
;; Piscine des Ormes — Crimson Dusk & Deep Rainstorm Variant
;; Proves live Fortran 2018 5-bounce GI re-baking from a pure Lisp spec swap!

(defworld piscine_sunset_storm "Piscine des Ormes — Crimson Dusk Storm")

(defmacro bay-7 (z0 dz)
  (defbay-windows z0 (+ z0 dz) (+ z0 (* 2 dz)) (+ z0 (* 3 dz)) (+ z0 (* 4 dz)) (+ z0 (* 5 dz)) (+ z0 (* 6 dz))))

(defmacro cols-6 (z0 dz)
  (defbay-columns z0 (+ z0 dz) (+ z0 (* 2 dz)) (+ z0 (* 3 dz)) (+ z0 (* 4 dz)) (+ z0 (* 5 dz))))

(bay-7 -11.0 3.8)
(cols-6 -10.5 4.7)

(deflight
  (azimuth -74.0)
  (elevation 14.0)
  (intensity 7.4)
  (sun-color 1.00 0.46 0.22)
  (sky-color 0.20 0.34 0.68)
  (bounce-tint 1.00 0.48 0.28)
  (shaft-density 0.68))

(defmaterial
  (wall 0.52 0.47 0.44)
  (tile 0.18 0.44 0.50)
  (deck 0.50 0.45 0.42)
  (puddle-level 0.85))

(defpost
  (exposure 0.15)
  (bodycam 1.0))

(defprop-box -8.8 0.0 -11.8 -7.3 0.72 -10.6)
(defprop-box 5.6 0.0 -8.4 6.5 0.52 -7.6)
