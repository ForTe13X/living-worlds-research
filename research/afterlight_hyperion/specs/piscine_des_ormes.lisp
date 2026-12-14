;; AFTERLIGHT-HYPERION — Cleanroom Homoiconic Lisp Architectural Spec
;; Scene 1: Piscine des Ormes (Golden Hour Abandoned French Indoor Pool)
;; Re-baking Fortran 2018 5-bounce radiosity + 6-lobe ambient cubes is driven purely from this spec.

(defworld piscine_des_ormes "Piscine des Ormes — Golden Hour")

(defmacro bay-7 (z0 dz)
  (defbay-windows z0 (+ z0 dz) (+ z0 (* 2 dz)) (+ z0 (* 3 dz)) (+ z0 (* 4 dz)) (+ z0 (* 5 dz)) (+ z0 (* 6 dz))))

(defmacro cols-6 (z0 dz)
  (defbay-columns z0 (+ z0 dz) (+ z0 (* 2 dz)) (+ z0 (* 3 dz)) (+ z0 (* 4 dz)) (+ z0 (* 5 dz))))

(bay-7 -11.0 3.8)
(cols-6 -10.5 4.7)

(deflight
  (azimuth -62.0)
  (elevation 25.0)
  (intensity 6.2)
  (sun-color 1.00 0.83 0.56)
  (sky-color 0.34 0.54 0.82)
  (bounce-tint 1.00 0.78 0.52)
  (shaft-density 0.52))

(defmaterial
  (wall 0.56 0.51 0.44)
  (tile 0.24 0.49 0.47)
  (deck 0.60 0.53 0.42)
  (puddle-level 0.62))

(defpost
  (exposure 0.05)
  (bodycam 1.0))

;; Foreground crate & concrete debris blocks
(defprop-box -8.8 0.0 -11.8 -7.3 0.72 -10.6)
(defprop-box 5.6 0.0 -8.4 6.5 0.52 -7.6)
