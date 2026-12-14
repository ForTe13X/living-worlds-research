! WHITEOUT-HYPERION — GCC 16.2 Fortran 2018 Arctic Valley Terrain, Turbulent Blizzard Solver,
! & 6x512x512 Seamless Photorealistic PBR + Sobel Normal/AO + Cyclops Iris-Vein Synthesizer!
! Zero external textures. Strictly compiled with -O3 -march=native -funroll-loops -Wall -Wextra -Werror.

module whiteout_arctic_pcg
  use iso_c_binding, only: c_int, c_float, c_double
  implicit none
  private
  public :: whiteout_f90_version
  public :: whiteout_f90_build_valley
  public :: whiteout_f90_synth_pbr_tex

  real(c_double), parameter :: PI = 3.14159265358979323846_c_double

contains

  pure function whiteout_f90_version() bind(C, name="whiteout_f90_version") result(ver)
    integer(c_int) :: ver
    ver = 20261214_c_int
  end function whiteout_f90_version

  pure function hash2(ix, iy, seed) result(r)
    integer, intent(in) :: ix, iy, seed
    real(c_double) :: r
    integer :: h
    h = ieor(ix * 374761393 + iy * 668265263 + seed * 1442695041, &
             ishft(ix * 1274126177 + iy * 1597334677, -13))
    h = h * 1274126177
    h = ieor(h, ishft(h, -16))
    r = real(iand(h, 65535), c_double) / 65535.0_c_double
  end function hash2

  pure function pnoise2(u, v, period, seed) result(val)
    real(c_double), intent(in) :: u, v
    integer, intent(in) :: period, seed
    real(c_double) :: val
    real(c_double) :: x, y, fx, fy, sx, sy, a, b, c, d
    integer :: x0, y0, x1, y1
    x = u * real(period, c_double)
    y = v * real(period, c_double)
    x0 = modulo(floor(x), period)
    y0 = modulo(floor(y), period)
    x1 = modulo(x0 + 1, period)
    y1 = modulo(y0 + 1, period)
    fx = x - real(floor(x), c_double)
    fy = y - real(floor(y), c_double)
    sx = fx * fx * (3.0_c_double - 2.0_c_double * fx)
    sy = fy * fy * (3.0_c_double - 2.0_c_double * fy)
    a = hash2(x0, y0, seed)
    b = hash2(x1, y0, seed)
    c = hash2(x0, y1, seed)
    d = hash2(x1, y1, seed)
    val = (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy
  end function pnoise2

  pure function fbm_tile(u, v, base_p, seed) result(acc)
    real(c_double), intent(in) :: u, v
    integer, intent(in) :: base_p, seed
    real(c_double) :: acc, amp
    integer :: oct, per
    acc = 0.0_c_double
    amp = 0.5_c_double
    per = base_p
    do oct = 1, 5
      acc = acc + amp * pnoise2(u, v, per, seed + oct * 97)
      per = per * 2
      amp = amp * 0.5_c_double
    end do
  end function fbm_tile

  ! Generates a 256x256 alpine glacial valley heightfield (meters) flanking a huge flat frozen lake!
  ! Lake spans x in [-650..+650], z in [-750..+650]; steep dark jagged ridges rise on east/west flanks & far pass!
  subroutine whiteout_f90_build_valley(n, out_h) bind(C, name="whiteout_f90_build_valley")
    integer(c_int), value :: n
    real(c_float), intent(out) :: out_h(n * n)
    integer :: ix, iz, idx
    real(c_double) :: u, v, wx, wz, lake_d, ridge, crag, h
    do iz = 0, n - 1
      v = real(iz, c_double) / real(n - 1, c_double)
      wz = (v - 0.5_c_double) * 1400.0_c_double
      do ix = 0, n - 1
        u = real(ix, c_double) / real(n - 1, c_double)
        wx = (u - 0.5_c_double) * 1400.0_c_double
        ! Steep dramatic black alpine mountain walls flanking BOTH sides of the frozen lake (like WHITEOUT Far Shore!)
        lake_d = max(0.0_c_double, (abs(wx) - 142.0_c_double) / 280.0_c_double)
        ridge = (lake_d ** 1.38_c_double) * 390.0_c_double
        if (wz < -320.0_c_double) then
          ridge = ridge + max(0.0_c_double, (-wz - 320.0_c_double) / 260.0_c_double) ** 1.45_c_double * 210.0_c_double &
                  * (0.28_c_double + 0.72_c_double * min(1.0_c_double, abs(wx) / 180.0_c_double))
        end if
        crag = abs(fbm_tile(u * 3.0_c_double, v * 3.0_c_double, 6, 301) - 0.5_c_double) * 2.0_c_double
        h = ridge * (0.50_c_double + 0.95_c_double * (1.0_c_double - crag))
        ! Subtle wind-scoured snow sastrugi ripples on the frozen lake (<= 0.12 m)
        if (h < 0.2_c_double) then
          h = 0.06_c_double * (fbm_tile(u * 6.0_c_double, v * 14.0_c_double, 8, 709) - 0.5_c_double)
        end if
        idx = iz * n + ix + 1
        out_h(idx) = real(h, c_float)
      end do
    end do
  end subroutine whiteout_f90_build_valley

  ! Synthesizes 6 x 512x512 seamless photorealistic Arctic & WHITEOUT PBR + Sobel Normal/AO Atlases!
  ! kind = 0: Scoured Glacial Blue-Grey Ice & Stress Cracks
  ! kind = 1: Wind-Rippled Packed Snow & Soot Drift
  ! kind = 2: Chipped Matte Charcoal Tank Armor + Exposed Grey Primer & Rust
  ! kind = 3: Bone-White Weathered Trooper Armor + Hairline Scratches & Frost
  ! kind = 4: Elephant-Seal Chalk-Grey Creased Leviathan Hide + Slate Freckles & Frost Creases
  ! kind = 5: Cyclops Sclera + Wine-Red Radial Iris Fibers + Copper Pinpoint + Capillary Veins!
  subroutine whiteout_f90_synth_pbr_tex(sz, kind, out_ar, out_na) bind(C, name="whiteout_f90_synth_pbr_tex")
    integer(c_int), value :: sz, kind
    real(c_float), intent(out) :: out_ar(4 * sz * sz)
    real(c_float), intent(out) :: out_na(4 * sz * sz)

    real(c_double), allocatable :: hmap(:,:)
    integer :: x, y, xm, xp, ym, yp, idx
    real(c_double) :: u, v, n1, n2, n3, h, r, g, b, rough, ao
    real(c_double) :: dx, dy, rad, ang, fibers, vein, gx, gy, gz, inv_l, frost, chip

    allocate(hmap(0:sz-1, 0:sz-1))

    do y = 0, sz - 1
      v = real(y, c_double) / real(sz, c_double)
      do x = 0, sz - 1
        u = real(x, c_double) / real(sz, c_double)
        n1 = fbm_tile(u, v, 4, 11 + kind * 53)
        n2 = fbm_tile(u, v, 12, 23 + kind * 71)
        n3 = fbm_tile(u, v, 32, 41 + kind * 89)

        select case (kind)
        case (0)
          ! 0: Scoured Glacial Blue-Grey Ice + Crisp Fracture Lines + Powder Snow Patches
          chip = abs(n1 - 0.5_c_double)
          vein = exp(-((abs(n2 - 0.48_c_double) * 28.0_c_double) ** 2))
          frost = max(0.0_c_double, min(1.0_c_double, (n1 - 0.54_c_double) * 5.2_c_double))
          r = 0.28_c_double + 0.14_c_double * n2 + 0.48_c_double * frost + 0.20_c_double * vein
          g = 0.34_c_double + 0.15_c_double * n2 + 0.46_c_double * frost + 0.22_c_double * vein
          b = 0.40_c_double + 0.16_c_double * n2 + 0.44_c_double * frost + 0.25_c_double * vein
          rough = 0.08_c_double + 0.12_c_double * n3 + 0.72_c_double * frost
          h = 0.12_c_double * n2 + 0.45_c_double * frost - 0.22_c_double * vein
          ao = 0.88_c_double + 0.12_c_double * (1.0_c_double - vein)

        case (1)
          ! 1: Wind-Rippled Packed Snow & Sastrugi Spindrift
          fibers = 0.5_c_double + 0.5_c_double * sin((v * 18.0_c_double + n1 * 3.8_c_double) * 2.0_c_double * PI)
          r = 0.74_c_double + 0.12_c_double * fibers + 0.06_c_double * n3
          g = 0.77_c_double + 0.12_c_double * fibers + 0.06_c_double * n3
          b = 0.82_c_double + 0.11_c_double * fibers + 0.05_c_double * n3
          rough = 0.74_c_double + 0.16_c_double * n2
          h = 0.35_c_double * fibers + 0.35_c_double * n1 + 0.15_c_double * n3
          ao = 0.84_c_double + 0.16_c_double * fibers

        case (2)
          ! 2: Chipped Matte Charcoal Tank Armor + Exposed Grey Primer + Chalky Road-Salt/Rust
          chip = max(0.0_c_double, min(1.0_c_double, (n2 - 0.66_c_double) * 9.0_c_double))
          frost = max(0.0_c_double, min(1.0_c_double, (n1 - 0.68_c_double) * 6.0_c_double))
          r = 0.11_c_double + 0.04_c_double * n3 + 0.24_c_double * chip + 0.42_c_double * frost
          g = 0.12_c_double + 0.04_c_double * n3 + 0.23_c_double * chip + 0.44_c_double * frost
          b = 0.14_c_double + 0.04_c_double * n3 + 0.22_c_double * chip + 0.48_c_double * frost
          rough = 0.72_c_double - 0.34_c_double * chip + 0.14_c_double * frost
          h = 0.22_c_double * n2 - 0.35_c_double * chip + 0.18_c_double * frost + 0.10_c_double * n3
          ao = 0.82_c_double + 0.18_c_double * (1.0_c_double - chip * 0.5_c_double)

        case (3)
          ! 3: Bone-White Weathered Trooper Ceramic Armor + Grey Undercoat Chips & Frost
          chip = max(0.0_c_double, min(1.0_c_double, (n2 - 0.72_c_double) * 11.0_c_double))
          r = 0.76_c_double - 0.36_c_double * chip + 0.06_c_double * n3
          g = 0.74_c_double - 0.34_c_double * chip + 0.06_c_double * n3
          b = 0.70_c_double - 0.30_c_double * chip + 0.06_c_double * n3
          rough = 0.44_c_double + 0.26_c_double * chip + 0.12_c_double * n3
          h = 0.15_c_double * n1 - 0.30_c_double * chip + 0.08_c_double * n3
          ao = 0.86_c_double + 0.14_c_double * (1.0_c_double - chip)

        case (4)
          ! 4: Deep Weathered Elephant-Seal Charcoal-Slate Creased Leviathan Hide + Snow Caught in Creases!
          fibers = abs(sin((v * 14.0_c_double + n1 * 5.2_c_double) * PI)) ** 0.50_c_double
          frost = max(0.0_c_double, min(1.0_c_double, (0.24_c_double - fibers) * 4.2_c_double))
          chip = max(0.0_c_double, min(1.0_c_double, (n2 - 0.56_c_double) * 5.5_c_double))
          r = 0.14_c_double + 0.11_c_double * fibers - 0.05_c_double * chip + 0.28_c_double * frost
          g = 0.16_c_double + 0.11_c_double * fibers - 0.05_c_double * chip + 0.30_c_double * frost
          b = 0.17_c_double + 0.11_c_double * fibers - 0.04_c_double * chip + 0.32_c_double * frost
          rough = 0.82_c_double - 0.18_c_double * n3
          h = 0.72_c_double * fibers + 0.25_c_double * n2 + 0.18_c_double * n3
          ao = 0.42_c_double + 0.58_c_double * fibers

        case default
          ! 5: High-Contrast Colossal Cyclops Eyeball (off-white dirty-snow sclera + bold crimson veins + deep wine-red radial iris!)
          dx = u - 0.5_c_double
          dy = v - 0.5_c_double
          rad = sqrt(dx * dx + dy * dy)
          ang = atan2(dy, dx)
          if (rad < 0.085_c_double) then
            r = 0.008_c_double; g = 0.008_c_double; b = 0.010_c_double
            if (sqrt((dx - 0.020_c_double)**2 + (dy + 0.015_c_double)**2) < 0.015_c_double) then
              r = 0.52_c_double; g = 0.22_c_double; b = 0.08_c_double
            end if
            rough = 0.04_c_double
            h = 0.18_c_double
            ao = 0.96_c_double
          else if (rad < 0.225_c_double) then
            fibers = 0.5_c_double + 0.5_c_double * sin(ang * 78.0_c_double + n2 * 10.0_c_double)
            fibers = 0.62_c_double * fibers + 0.38_c_double * (0.5_c_double + 0.5_c_double * cos(ang * 156.0_c_double - n3 * 7.0_c_double))
            chip = max(0.0_c_double, min(1.0_c_double, (rad - 0.190_c_double) / 0.035_c_double))
            r = (0.36_c_double + 0.34_c_double * fibers) * (1.0_c_double - 0.72_c_double * chip)
            g = (0.032_c_double + 0.042_c_double * fibers) * (1.0_c_double - 0.68_c_double * chip)
            b = (0.028_c_double + 0.038_c_double * fibers) * (1.0_c_double - 0.65_c_double * chip)
            rough = 0.05_c_double
            h = 0.35_c_double + 0.35_c_double * fibers
            ao = 0.82_c_double + 0.18_c_double * fibers
          else
            vein = exp(-((abs(sin(ang * 15.0_c_double + n1 * 8.0_c_double)) * 16.0_c_double) ** 2)) &
                 * max(0.0_c_double, min(1.0_c_double, (rad - 0.22_c_double) * 4.5_c_double))
            vein = vein + 0.65_c_double * exp(-((abs(cos(ang * 25.0_c_double - n2 * 9.0_c_double)) * 19.0_c_double) ** 2)) &
                 * max(0.0_c_double, min(1.0_c_double, (rad - 0.25_c_double) * 4.8_c_double))
            vein = min(1.0_c_double, vein)
            r = 0.68_c_double + 0.08_c_double * n2 - 0.24_c_double * vein
            g = 0.66_c_double + 0.07_c_double * n2 - 0.56_c_double * vein
            b = 0.62_c_double + 0.07_c_double * n2 - 0.54_c_double * vein
            rough = 0.07_c_double + 0.05_c_double * n3
            h = 0.50_c_double + 0.16_c_double * vein + 0.05_c_double * n3
            ao = 0.90_c_double - 0.14_c_double * vein
          end if
        end select

        hmap(x, y) = h
        idx = (y * sz + x) * 4
        out_ar(idx + 1) = real(max(0.01_c_double, min(0.99_c_double, r)), c_float)
        out_ar(idx + 2) = real(max(0.01_c_double, min(0.99_c_double, g)), c_float)
        out_ar(idx + 3) = real(max(0.01_c_double, min(0.99_c_double, b)), c_float)
        out_ar(idx + 4) = real(max(0.03_c_double, min(0.98_c_double, rough)), c_float)
        out_na(idx + 4) = real(max(0.25_c_double, min(1.00_c_double, ao)), c_float)
      end do
    end do

    ! Exact periodic 3x3 Sobel normal map pass
    do y = 0, sz - 1
      ym = modulo(y - 1, sz)
      yp = modulo(y + 1, sz)
      do x = 0, sz - 1
        xm = modulo(x - 1, sz)
        xp = modulo(x + 1, sz)
        gx = (hmap(xp, ym) + 2.0_c_double * hmap(xp, y) + hmap(xp, yp)) &
           - (hmap(xm, ym) + 2.0_c_double * hmap(xm, y) + hmap(xm, yp))
        gy = (hmap(xm, yp) + 2.0_c_double * hmap(x, yp) + hmap(xp, yp)) &
           - (hmap(xm, ym) + 2.0_c_double * hmap(x, ym) + hmap(xp, ym))
        gx = -gx * 2.6_c_double
        gy = -gy * 2.6_c_double
        gz = 1.0_c_double
        inv_l = 1.0_c_double / sqrt(gx * gx + gy * gy + gz * gz)
        idx = (y * sz + x) * 4
        out_na(idx + 1) = real(gx * inv_l, c_float)
        out_na(idx + 2) = real(gy * inv_l, c_float)
        out_na(idx + 3) = real(gz * inv_l, c_float)
      end do
    end do

    deallocate(hmap)
  end subroutine whiteout_f90_synth_pbr_tex

end module whiteout_arctic_pcg
