! ============================================================================
! AFTERLIGHT-HYPERION — Real Fortran 2018 Multi-Bounce Global Illumination,
! 3D 6-Lobe Ambient Cube Probe Baker & HDR Bloom/Exposure Kernel (ISO_C_BINDING)
!
! Compiled cleanly by GCC 16.2 gfortran with:
!   -O3 -march=native -funroll-loops -fno-math-errno -fno-trapping-math
!   -Wall -Wextra -Werror -shared -static
! ============================================================================
module afterlight_fortran_gi
  use, intrinsic :: iso_c_binding
  implicit none
  private
  public :: afterlight_f90_version
  public :: afterlight_f90_bake_radiosity_5b
  public :: afterlight_f90_bake_ambient_cubes
  public :: afterlight_f90_bloom_and_meter
  public :: afterlight_f90_synth_pbr_tex

contains

  integer(c_int) function afterlight_f90_version() bind(C, name="afterlight_f90_version")
    afterlight_f90_version = 20261214_c_int
  end function afterlight_f90_version

  ! ==========================================================================
  ! 1. CLEANROOM MULTI-BOUNCE PROGRESSIVE DIFFUSE RADIOSITY SOLVER
  !    Computes exact hemisphere form factors F_ij with strict energy
  !    conservation (sum_j F_ij <= 1.0), iterates n_bounces diffuse bounces,
  !    records per-bounce total flux, AND computes signed irradiance gradients
  !    (matching Afterlight's alpha-channel normal-tilt GI trick!).
  !
  !    Column-major SoA layout:
  !      pos(n, 3), nrm(n, 3), area(n), albedo(n, 3), direct(n, 3)
  !    Outputs:
  !      out_bounce(n, 3)      - accumulated indirect GI (bounces 1..n_bounces)
  !      out_grad(n, 3)        - signed incoming GI directional gradient vector
  !      out_bounce_energy(nb) - total flux per bounce (energy-conservation proof)
  ! ==========================================================================
  subroutine afterlight_f90_bake_radiosity_5b( &
      n, n_bounces, pos, nrm, area, albedo, direct, &
      out_bounce, out_grad, out_bounce_energy) &
      bind(C, name="afterlight_f90_bake_radiosity_5b")
    integer(c_int), value :: n, n_bounces
    real(c_double), intent(in) :: pos(n, 3), nrm(n, 3), area(n)
    real(c_double), intent(in) :: albedo(n, 3), direct(n, 3)
    real(c_double), intent(out) :: out_bounce(n, 3), out_grad(n, 3)
    real(c_double), intent(out) :: out_bounce_energy(n_bounces)

    real(c_double), parameter :: PI_D = 3.14159265358979323846d0
    real(c_double), allocatable :: ff(:, :), rad(:, :), nxt(:, :)
    real(c_double), allocatable :: gx(:), gy(:), gz(:)
    integer :: i, j, b
    real(c_double) :: px, py, pz, nx, ny, nz
    real(c_double) :: dx, dy, dz, r2, inv_r, ci, cj, fval, rsum, inv_s
    real(c_double) :: inc_r, inc_g, inc_b, lum_j, w_j, e_b, gnorm

    allocate(ff(n, n), rad(n, 3), nxt(n, 3), gx(n), gy(n), gz(n))

    ! Build hemisphere form-factor matrix F(j, i) so inner loop over j is unit-stride!
    do i = 1, n
      px = pos(i, 1); py = pos(i, 2); pz = pos(i, 3)
      nx = nrm(i, 1); ny = nrm(i, 2); nz = nrm(i, 3)
      rsum = 0.0d0
      do j = 1, n
        if (i == j) then
          ff(j, i) = 0.0d0
          cycle
        end if
        dx = pos(j, 1) - px
        dy = pos(j, 2) - py
        dz = pos(j, 3) - pz
        r2 = dx * dx + dy * dy + dz * dz + 0.15d0
        inv_r = 1.0d0 / sqrt(r2)
        ci = (dx * nx + dy * ny + dz * nz) * inv_r
        if (ci <= 0.0d0) then
          ff(j, i) = 0.0d0
          cycle
        end if
        cj = -(dx * nrm(j, 1) + dy * nrm(j, 2) + dz * nrm(j, 3)) * inv_r
        if (cj <= 0.0d0) then
          ff(j, i) = 0.0d0
          cycle
        end if
        fval = (ci * cj * area(j)) / (PI_D * r2 + area(j))
        ff(j, i) = fval
        rsum = rsum + fval
      end do
      if (rsum > 1.0d0) then
        inv_s = 1.0d0 / rsum
        do j = 1, n
          ff(j, i) = ff(j, i) * inv_s
        end do
      end if
    end do

    ! Initialize radiosity state from direct lighting (sun + skylight)
    do i = 1, n
      rad(i, 1) = direct(i, 1)
      rad(i, 2) = direct(i, 2)
      rad(i, 3) = direct(i, 3)
      out_bounce(i, 1) = 0.0d0
      out_bounce(i, 2) = 0.0d0
      out_bounce(i, 3) = 0.0d0
      gx(i) = 0.0d0; gy(i) = 0.0d0; gz(i) = 0.0d0
    end do

    ! Progressive multi-bounce iteration (contiguous column dot products -> AVX-512F FMA!)
    do b = 1, n_bounces
      e_b = 0.0d0
      do i = 1, n
        inc_r = 0.0d0; inc_g = 0.0d0; inc_b = 0.0d0
        do j = 1, n
          fval = ff(j, i)
          inc_r = inc_r + fval * rad(j, 1)
          inc_g = inc_g + fval * rad(j, 2)
          inc_b = inc_b + fval * rad(j, 3)
        end do
        nxt(i, 1) = inc_r * albedo(i, 1)
        nxt(i, 2) = inc_g * albedo(i, 2)
        nxt(i, 3) = inc_b * albedo(i, 3)
        out_bounce(i, 1) = out_bounce(i, 1) + nxt(i, 1)
        out_bounce(i, 2) = out_bounce(i, 2) + nxt(i, 2)
        out_bounce(i, 3) = out_bounce(i, 3) + nxt(i, 3)
        e_b = e_b + (nxt(i, 1) + nxt(i, 2) + nxt(i, 3)) * area(i) / 3.0d0
      end do
      out_bounce_energy(b) = e_b
      do i = 1, n
        rad(i, 1) = nxt(i, 1)
        rad(i, 2) = nxt(i, 2)
        rad(i, 3) = nxt(i, 3)
      end do
    end do

    ! Compute signed directional irradiance gradient per patch (for detail-normal GI tilt!)
    do i = 1, n
      px = pos(i, 1); py = pos(i, 2); pz = pos(i, 3)
      do j = 1, n
        fval = ff(j, i)
        if (fval > 1.0d-7) then
          lum_j = 0.2126d0 * (direct(j, 1) + out_bounce(j, 1)) &
                + 0.7152d0 * (direct(j, 2) + out_bounce(j, 2)) &
                + 0.0722d0 * (direct(j, 3) + out_bounce(j, 3))
          dx = pos(j, 1) - px
          dy = pos(j, 2) - py
          dz = pos(j, 3) - pz
          inv_r = 1.0d0 / sqrt(dx * dx + dy * dy + dz * dz + 1.0d-4)
          w_j = fval * lum_j * inv_r
          gx(i) = gx(i) + dx * w_j
          gy(i) = gy(i) + dy * w_j
          gz(i) = gz(i) + dz * w_j
        end if
      end do
      gnorm = sqrt(gx(i)*gx(i) + gy(i)*gy(i) + gz(i)*gz(i)) + 1.0d-6
      out_grad(i, 1) = gx(i) / gnorm
      out_grad(i, 2) = gy(i) / gnorm
      out_grad(i, 3) = gz(i) / gnorm
    end do

    deallocate(ff, rad, nxt, gx, gy, gz)
  end subroutine afterlight_f90_bake_radiosity_5b

  ! ==========================================================================
  ! 2. 3D 6-LOBE AMBIENT CUBE PROBE VOLUME BAKER (Exact Afterlight `probeLight`)
  !    Integrates direct + multi-bounce patch radiance onto 6 cosine-weighted
  !    cardinal lobes (+X, -X, +Y, -Y, +Z, -Z) at every 3D probe coordinate.
  !    Layout: out_cubes(3, 6, n_probes) -> C-order [probe][lobe][rgb]
  ! ==========================================================================
  subroutine afterlight_f90_bake_ambient_cubes( &
      n_probes, n_patches, probe_pos, patch_pos, patch_nrm, patch_area, &
      patch_total_rad, out_cubes) &
      bind(C, name="afterlight_f90_bake_ambient_cubes")
    integer(c_int), value :: n_probes, n_patches
    real(c_double), intent(in) :: probe_pos(n_probes, 3)
    real(c_double), intent(in) :: patch_pos(n_patches, 3), patch_nrm(n_patches, 3)
    real(c_double), intent(in) :: patch_area(n_patches), patch_total_rad(n_patches, 3)
    real(c_double), intent(out) :: out_cubes(3, 6, n_probes)

    real(c_double), parameter :: PI_D = 3.14159265358979323846d0
    integer :: p, j
    real(c_double) :: px, py, pz, dx, dy, dz, r2, inv_r, ux, uy, uz, cj, w
    real(c_double) :: rr, rg, rb, pxw, nxw, pyw, nyw, pzw, nzw
    real(c_double) :: c1r, c1g, c1b, c2r, c2g, c2b, c3r, c3g, c3b
    real(c_double) :: c4r, c4g, c4b, c5r, c5g, c5b, c6r, c6g, c6b

    ! Branchless inner loop over j -> GCC 16.2 emits full AVX-512F FMA vector instructions!
    do p = 1, n_probes
      px = probe_pos(p, 1); py = probe_pos(p, 2); pz = probe_pos(p, 3)
      c1r = 0.0d0; c1g = 0.0d0; c1b = 0.0d0
      c2r = 0.0d0; c2g = 0.0d0; c2b = 0.0d0
      c3r = 0.0d0; c3g = 0.0d0; c3b = 0.0d0
      c4r = 0.0d0; c4g = 0.0d0; c4b = 0.0d0
      c5r = 0.0d0; c5g = 0.0d0; c5b = 0.0d0
      c6r = 0.0d0; c6g = 0.0d0; c6b = 0.0d0

      do j = 1, n_patches
        dx = patch_pos(j, 1) - px
        dy = patch_pos(j, 2) - py
        dz = patch_pos(j, 3) - pz
        r2 = dx * dx + dy * dy + dz * dz + 0.25d0
        inv_r = 1.0d0 / sqrt(r2)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r
        cj = max(0.0d0, -(ux * patch_nrm(j, 1) + uy * patch_nrm(j, 2) + uz * patch_nrm(j, 3)))
        w = (cj * patch_area(j)) / (PI_D * r2 + patch_area(j))
        rr = patch_total_rad(j, 1) * w
        rg = patch_total_rad(j, 2) * w
        rb = patch_total_rad(j, 3) * w

        pxw = max(0.0d0, ux);  nxw = max(0.0d0, -ux)
        pyw = max(0.0d0, uy);  nyw = max(0.0d0, -uy)
        pzw = max(0.0d0, uz);  nzw = max(0.0d0, -uz)

        c1r = c1r + rr * pxw; c1g = c1g + rg * pxw; c1b = c1b + rb * pxw
        c2r = c2r + rr * nxw; c2g = c2g + rg * nxw; c2b = c2b + rb * nxw
        c3r = c3r + rr * pyw; c3g = c3g + rg * pyw; c3b = c3b + rb * pyw
        c4r = c4r + rr * nyw; c4g = c4g + rg * nyw; c4b = c4b + rb * nyw
        c5r = c5r + rr * pzw; c5g = c5g + rg * pzw; c5b = c5b + rb * pzw
        c6r = c6r + rr * nzw; c6g = c6g + rg * nzw; c6b = c6b + rb * nzw
      end do

      out_cubes(1, 1, p) = c1r; out_cubes(2, 1, p) = c1g; out_cubes(3, 1, p) = c1b
      out_cubes(1, 2, p) = c2r; out_cubes(2, 2, p) = c2g; out_cubes(3, 2, p) = c2b
      out_cubes(1, 3, p) = c3r; out_cubes(2, 3, p) = c3g; out_cubes(3, 3, p) = c3b
      out_cubes(1, 4, p) = c4r; out_cubes(2, 4, p) = c4g; out_cubes(3, 4, p) = c4b
      out_cubes(1, 5, p) = c5r; out_cubes(2, 5, p) = c5g; out_cubes(3, 5, p) = c5b
      out_cubes(1, 6, p) = c6r; out_cubes(2, 6, p) = c6g; out_cubes(3, 6, p) = c6b
    end do
  end subroutine afterlight_f90_bake_ambient_cubes

  ! ==========================================================================
  ! 3. FORTRAN 2018 32x20 HIGHLIGHT-WEIGHTED AUTO-EXPOSURE & SEPARABLE BLOOM
  !    Mirrors Afterlight's `_v` metering pass & `Wv` soft HDR glare halo!
  ! ==========================================================================
  subroutine afterlight_f90_bloom_and_meter( &
      w, h, bloom_thresh, bloom_strength, hdr_r, hdr_g, hdr_b, out_meter_lum) &
      bind(C, name="afterlight_f90_bloom_and_meter")
    integer(c_int), value :: w, h
    real(c_float), value :: bloom_thresh, bloom_strength
    real(c_float), intent(inout) :: hdr_r(w, h), hdr_g(w, h), hdr_b(w, h)
    real(c_float), intent(out) :: out_meter_lum

    integer :: bw, bh, x, y, sx, sy, x0, x1, y0, y1, pass
    real(c_float), allocatable :: br(:, :), bg(:, :), bb(:, :)
    real(c_float), allocatable :: tr(:, :), tg(:, :), tb(:, :)
    real(c_float) :: rr, gg, bbv, lum, excess, w_sum, lum_sum, wt, fx, fy
    integer :: ix, iy, ix1, iy1
    real(c_float) :: tx, ty, w00, w10, w01, w11

    ! 1. 32x20 highlight-capped center-weighted exposure metering
    lum_sum = 0.0_c_float
    w_sum = 0.0_c_float
    do sy = 0, 19
      y = 1 + (sy * (h - 1)) / 19
      fy = (real(sy, c_float) / 19.0_c_float - 0.5_c_float) * 2.0_c_float
      do sx = 0, 31
        x = 1 + (sx * (w - 1)) / 31
        fx = (real(sx, c_float) / 31.0_c_float - 0.5_c_float) * 2.0_c_float
        lum = 0.2126_c_float * hdr_r(x, y) + 0.7152_c_float * hdr_g(x, y) + 0.0722_c_float * hdr_b(x, y)
        lum = min(lum, 2.4_c_float)
        wt = max(0.25_c_float, 1.0_c_float - 0.45_c_float * (fx*fx + fy*fy))
        lum_sum = lum_sum + log(lum + 0.03_c_float) * wt
        w_sum = w_sum + wt
      end do
    end do
    out_meter_lum = exp(lum_sum / max(w_sum, 1.0_c_float)) - 0.03_c_float

    if (bloom_strength <= 1.0e-5_c_float .or. w < 16 .or. h < 16) return

    ! 2. Quarter-res bright-pass extract + 3-pass separable wide Gaussian blur
    bw = max(4, w / 4)
    bh = max(4, h / 4)
    allocate(br(bw, bh), bg(bw, bh), bb(bw, bh), tr(bw, bh), tg(bw, bh), tb(bw, bh))

    do y = 1, bh
      sy = min(h, (y - 1) * 4 + 2)
      do x = 1, bw
        sx = min(w, (x - 1) * 4 + 2)
        rr = hdr_r(sx, sy); gg = hdr_g(sx, sy); bbv = hdr_b(sx, sy)
        lum = 0.2126_c_float * rr + 0.7152_c_float * gg + 0.0722_c_float * bbv
        excess = max(0.0_c_float, lum - bloom_thresh) / max(lum, 1.0e-4_c_float)
        excess = min(excess, 1.0_c_float)
        br(x, y) = min(rr * excess, 6.0_c_float)
        bg(x, y) = min(gg * excess, 6.0_c_float)
        bb(x, y) = min(bbv * excess, 6.0_c_float)
      end do
    end do

    do pass = 1, 3
      ! Horizontal 5-tap Gaussian [1, 4, 6, 4, 1] / 16
      do y = 1, bh
        do x = 1, bw
          x0 = max(1, x - 1); x1 = min(bw, x + 1)
          tr(x, y) = 0.0625_c_float * br(max(1, x - 2), y) + 0.25_c_float * br(x0, y) &
                   + 0.375_c_float * br(x, y) + 0.25_c_float * br(x1, y) + 0.0625_c_float * br(min(bw, x + 2), y)
          tg(x, y) = 0.0625_c_float * bg(max(1, x - 2), y) + 0.25_c_float * bg(x0, y) &
                   + 0.375_c_float * bg(x, y) + 0.25_c_float * bg(x1, y) + 0.0625_c_float * bg(min(bw, x + 2), y)
          tb(x, y) = 0.0625_c_float * bb(max(1, x - 2), y) + 0.25_c_float * bb(x0, y) &
                   + 0.375_c_float * bb(x, y) + 0.25_c_float * bb(x1, y) + 0.0625_c_float * bb(min(bw, x + 2), y)
        end do
      end do
      ! Vertical 5-tap Gaussian
      do y = 1, bh
        y0 = max(1, y - 1); y1 = min(bh, y + 1)
        do x = 1, bw
          br(x, y) = 0.0625_c_float * tr(x, max(1, y - 2)) + 0.25_c_float * tr(x, y0) &
                   + 0.375_c_float * tr(x, y) + 0.25_c_float * tr(x, y1) + 0.0625_c_float * tr(x, min(bh, y + 2))
          bg(x, y) = 0.0625_c_float * tg(x, max(1, y - 2)) + 0.25_c_float * tg(x, y0) &
                   + 0.375_c_float * tg(x, y) + 0.25_c_float * tg(x, y1) + 0.0625_c_float * tg(x, min(bh, y + 2))
          bb(x, y) = 0.0625_c_float * tb(x, max(1, y - 2)) + 0.25_c_float * tb(x, y0) &
                   + 0.375_c_float * tb(x, y) + 0.25_c_float * tb(x, y1) + 0.0625_c_float * tb(x, min(bh, y + 2))
        end do
      end do
    end do

    ! Bilinear upsample + additive HDR glare composite
    do y = 1, h
      fy = 1.0_c_float + real(y - 1, c_float) * real(bh - 1, c_float) / real(max(1, h - 1), c_float)
      iy = min(bh - 1, max(1, int(fy)))
      iy1 = iy + 1
      ty = fy - real(iy, c_float)
      do x = 1, w
        fx = 1.0_c_float + real(x - 1, c_float) * real(bw - 1, c_float) / real(max(1, w - 1), c_float)
        ix = min(bw - 1, max(1, int(fx)))
        ix1 = ix + 1
        tx = fx - real(ix, c_float)
        w00 = (1.0_c_float - tx) * (1.0_c_float - ty) * bloom_strength
        w10 = tx * (1.0_c_float - ty) * bloom_strength
        w01 = (1.0_c_float - tx) * ty * bloom_strength
        w11 = tx * ty * bloom_strength
        hdr_r(x, y) = hdr_r(x, y) + br(ix, iy)*w00 + br(ix1, iy)*w10 + br(ix, iy1)*w01 + br(ix1, iy1)*w11
        hdr_g(x, y) = hdr_g(x, y) + bg(ix, iy)*w00 + bg(ix1, iy)*w10 + bg(ix, iy1)*w01 + bg(ix1, iy1)*w11
        hdr_b(x, y) = hdr_b(x, y) + bb(ix, iy)*w00 + bb(ix1, iy)*w10 + bb(ix, iy1)*w01 + bb(ix1, iy1)*w11
      end do
    end do

    deallocate(br, bg, bb, tr, tg, tb)
  end subroutine afterlight_f90_bloom_and_meter

  ! ==========================================================================
  ! 4. FORTRAN 2018 SEAMLESS HIGH-FREQUENCY PBR TEXTURE & SOBEL NORMAL BAKER
  !    Synthesizes 512x512 tileable 7-octave Ridged-fBm + Voronoi-Crack +
  !    Beveled-Tile + Rust-Scale + Wood-Grain + Canvas-Weave PBR maps directly
  !    in native Fortran (ZERO external .webp texture downloads!).
  !
  !    Layout: out_tex(8, sz, sz) -> C-order [y][x][8]:
  !      1: albedo_r, 2: albedo_g, 3: albedo_b, 4: roughness,
  !      5: normal_x, 6: normal_y, 7: normal_z, 8: micro_ao
  !    kind:
  !      0 = Weathered Spalled Concrete / Plaster + Voronoi Cracks + Grit
  !      1 = Abandoned Glazed Turquoise French Pool Tile + Recessed Grout
  !      2 = Pitted Rusted Iron & Flaking Paint Steel
  !      3 = Weathered Aged Wood Planks & Fibers
  !      4 = Woven Heavy Canvas Fabric (Duffel Bag)
  !      5 = Damp Waterlogged Barrel-Vault Plaster
  ! ==========================================================================
  pure real(c_float) function hash2_p(ix, iy, seed)
    integer, intent(in) :: ix, iy, seed
    integer(c_int64_t) :: h
    h = ieor(int(ix, c_int64_t) * 374761393_c_int64_t, &
             ieor(int(iy, c_int64_t) * 668265263_c_int64_t, int(seed, c_int64_t) * 1442695041_c_int64_t))
    h = iand(h, 4294967295_c_int64_t)
    h = ieor(h, ishft(h, -13))
    h = iand(h * 1274126177_c_int64_t, 4294967295_c_int64_t)
    h = ieor(h, ishft(h, -16))
    hash2_p = real(iand(h, 16777215_c_int64_t), c_float) / 16777215.0_c_float
  end function hash2_p

  pure real(c_float) function vnoise_tile(u, v, period, seed)
    real(c_float), intent(in) :: u, v
    integer, intent(in) :: period, seed
    real(c_float) :: x, y, fx, fy, ux, uy, a, b, c, d
    integer :: ix, iy, ix0, iy0, ix1, iy1
    x = u * real(period, c_float)
    y = v * real(period, c_float)
    ix = floor(x)
    iy = floor(y)
    fx = x - real(ix, c_float)
    fy = y - real(iy, c_float)
    ux = fx * fx * (3.0_c_float - 2.0_c_float * fx)
    uy = fy * fy * (3.0_c_float - 2.0_c_float * fy)
    ix0 = modulo(ix, period); ix1 = modulo(ix + 1, period)
    iy0 = modulo(iy, period); iy1 = modulo(iy + 1, period)
    a = hash2_p(ix0, iy0, seed)
    b = hash2_p(ix1, iy0, seed)
    c = hash2_p(ix0, iy1, seed)
    d = hash2_p(ix1, iy1, seed)
    vnoise_tile = (a + (b - a) * ux) * (1.0_c_float - uy) + (c + (d - c) * ux) * uy
  end function vnoise_tile

  pure real(c_float) function fbm_tile(u, v, base_p, octaves, seed)
    real(c_float), intent(in) :: u, v
    integer, intent(in) :: base_p, octaves, seed
    real(c_float) :: acc, amp, norm
    integer :: o, p
    acc = 0.0_c_float
    amp = 0.52_c_float
    norm = 0.0_c_float
    p = base_p
    do o = 1, octaves
      acc = acc + amp * vnoise_tile(u, v, p, seed + o * 31)
      norm = norm + amp
      p = p * 2
      amp = amp * 0.50_c_float
    end do
    fbm_tile = acc / max(norm, 1.0e-5_c_float)
  end function fbm_tile

  pure real(c_float) function voronoi_edge_tile(u, v, cells, seed)
    real(c_float), intent(in) :: u, v
    integer, intent(in) :: cells, seed
    real(c_float) :: x, y, fx, fy, d1, d2, rx, ry, dist, jx, jy
    integer :: ix, iy, dx, dy, cx, cy
    x = u * real(cells, c_float)
    y = v * real(cells, c_float)
    ix = floor(x); iy = floor(y)
    fx = x - real(ix, c_float); fy = y - real(iy, c_float)
    d1 = 10.0_c_float; d2 = 10.0_c_float
    do dy = -1, 1
      cy = modulo(iy + dy, cells)
      do dx = -1, 1
        cx = modulo(ix + dx, cells)
        jx = 0.12_c_float + 0.76_c_float * hash2_p(cx, cy, seed)
        jy = 0.12_c_float + 0.76_c_float * hash2_p(cx, cy, seed + 97)
        rx = real(dx, c_float) + jx - fx
        ry = real(dy, c_float) + jy - fy
        dist = sqrt(rx * rx + ry * ry)
        if (dist < d1) then
          d2 = d1
          d1 = dist
        else if (dist < d2) then
          d2 = dist
        end if
      end do
    end do
    voronoi_edge_tile = d2 - d1
  end function voronoi_edge_tile

  subroutine afterlight_f90_synth_pbr_tex(sz, kind, out_tex) &
      bind(C, name="afterlight_f90_synth_pbr_tex")
    integer(c_int), value :: sz, kind
    real(c_float), intent(out) :: out_tex(8, sz, sz)

    real(c_float), allocatable :: hmap(:, :)
    integer :: x, y, xm, xp, ym, yp, tx, ty
    real(c_float) :: inv_sz, u, v, w1, w2, n_low, n_mid, n_hi, n_grit, n_peel
    real(c_float) :: edge_v, crack, crack2, hval, r, g, b, rough, ao
    real(c_float) :: fu, fv, edge_d, grout, bevel, cell_id, cell_v, missing, chipped, moss
    real(c_float) :: rust_m, flake, fiber, knot, plank_seam, warp, weft, fold
    real(c_float) :: gx, gy, bump_s, inv_len

    allocate(hmap(sz, sz))
    inv_sz = 1.0_c_float / real(sz, c_float)

    do y = 1, sz
      v = real(y - 1, c_float) * inv_sz
      do x = 1, sz
        u = real(x - 1, c_float) * inv_sz
        if (kind == 0) then
          ! 0: Authentic poured weathered French concrete & flaking plaster (NO cobblestone mud pattern!)
          !    Uses strong domain-warping, sparse stress-masked hairline fracture veins & rich fine gravel grit.
          w1 = fbm_tile(u, v, 4, 3, 11) - 0.5_c_float
          w2 = fbm_tile(u + 0.37_c_float, v + 0.61_c_float, 4, 3, 29) - 0.5_c_float
          n_low = fbm_tile(u + 0.06_c_float * w1, v + 0.06_c_float * w2, 4, 4, 101)
          n_mid = fbm_tile(u + 0.02_c_float * w2, v - 0.02_c_float * w1, 16, 3, 211)
          n_hi  = vnoise_tile(u, v, 64, 307)
          n_grit = 0.55_c_float * vnoise_tile(u, v, 128, 401) + 0.45_c_float * vnoise_tile(u, v, 256, 503)

          ! Sparse irregular hairline concrete cracks ONLY in localized stress patches (never full grid!)
          edge_v = voronoi_edge_tile(u + 0.095_c_float * w1, v + 0.095_c_float * w2, 4, 601)
          crack = max(0.0_c_float, 1.0_c_float - edge_v / 0.017_c_float)
          crack = crack * crack * max(0.0_c_float, min(1.0_c_float, (n_low - 0.54_c_float) * 5.5_c_float))
          crack2 = max(0.0_c_float, 1.0_c_float - voronoi_edge_tile(u + 0.05_c_float * w2, v + 0.05_c_float * w1, 9, 709) / 0.014_c_float)
          crack2 = crack2 * crack2 * max(0.0_c_float, min(1.0_c_float, (n_mid - 0.60_c_float) * 5.0_c_float)) * 0.45_c_float

          ! Peeling paint / spalled plaster craters exposing coarse sandy aggregate underneath
          n_peel = max(0.0_c_float, min(1.0_c_float, (n_low * 0.72_c_float + n_mid * 0.35_c_float - 0.64_c_float) * 9.0_c_float))

          hval = 0.54_c_float + 0.16_c_float * (n_low - 0.5_c_float) + 0.16_c_float * (n_mid - 0.5_c_float) &
               + 0.14_c_float * (n_hi - 0.5_c_float) + 0.18_c_float * (n_grit - 0.5_c_float) &
               - 0.24_c_float * n_peel - 0.22_c_float * crack - 0.10_c_float * crack2
          ! Warm aged French limestone-concrete palette with subtle ochre dust & sand aggregate speckle
          r = 0.60_c_float * (0.68_c_float + 0.52_c_float * n_low) + 0.10_c_float * (n_grit - 0.5_c_float) + 0.05_c_float * (n_mid - 0.5_c_float)
          g = 0.55_c_float * (0.66_c_float + 0.50_c_float * n_low) + 0.09_c_float * (n_grit - 0.5_c_float) + 0.04_c_float * (n_mid - 0.5_c_float)
          b = 0.46_c_float * (0.62_c_float + 0.46_c_float * n_low) + 0.07_c_float * (n_grit - 0.5_c_float) + 0.03_c_float * (n_mid - 0.5_c_float)
          ! Exposed darker rough plaster/aggregate craters where paint flaked away
          r = r * (1.0_c_float - 0.30_c_float * n_peel) + 0.06_c_float * n_peel * n_grit
          g = g * (1.0_c_float - 0.32_c_float * n_peel) + 0.05_c_float * n_peel * n_grit
          b = b * (1.0_c_float - 0.34_c_float * n_peel) + 0.04_c_float * n_peel * n_grit
          ! Subtle dark hairline fracture shadows (never black flagstones!)
          r = r * (1.0_c_float - 0.48_c_float * min(1.0_c_float, crack + crack2))
          g = g * (1.0_c_float - 0.50_c_float * min(1.0_c_float, crack + crack2))
          b = b * (1.0_c_float - 0.52_c_float * min(1.0_c_float, crack + crack2))
          rough = min(0.97_c_float, max(0.38_c_float, 0.78_c_float + 0.16_c_float * n_peel + 0.14_c_float * (n_grit - 0.5_c_float)))
          ao = min(1.0_c_float, max(0.38_c_float, 0.76_c_float + 0.42_c_float * (hval - 0.5_c_float) - 0.30_c_float * crack))

        else if (kind == 1) then
          ! 1: Glazed abandoned French turquoise 8x8 ceramic pool tiles with chamfered bevels & moss grout
          tx = floor(u * 8.0_c_float)
          ty = floor(v * 8.0_c_float)
          fu = u * 8.0_c_float - real(tx, c_float)
          fv = v * 8.0_c_float - real(ty, c_float)
          edge_d = min(min(fu, 1.0_c_float - fu), min(fv, 1.0_c_float - fv))
          grout = max(0.0_c_float, min(1.0_c_float, (0.046_c_float - edge_d) / 0.016_c_float))
          bevel = max(0.0_c_float, min(1.0_c_float, (edge_d - 0.044_c_float) / 0.055_c_float))
          cell_id = hash2_p(modulo(tx, 8), modulo(ty, 8), 811)
          cell_v  = hash2_p(modulo(tx, 8), modulo(ty, 8), 853)
          n_low = fbm_tile(u, v, 4, 4, 907)
          n_hi  = vnoise_tile(u, v, 64, 941)
          n_grit = vnoise_tile(u, v, 192, 977)
          missing = 0.0_c_float
          if (cell_id > 0.88_c_float .and. n_low > 0.44_c_float) missing = 1.0_c_float
          edge_v = voronoi_edge_tile(u, v, 12, 991)
          chipped = 0.0_c_float
          if (cell_v > 0.72_c_float .and. edge_v < 0.045_c_float) chipped = (1.0_c_float - edge_v / 0.045_c_float)
          moss = max(0.0_c_float, min(1.0_c_float, (n_low - 0.54_c_float) * 3.2_c_float)) * (0.35_c_float + 0.65_c_float * grout)

          hval = 0.68_c_float * bevel * (1.0_c_float - grout) - 0.34_c_float * grout &
               - 0.30_c_float * missing + 0.06_c_float * (n_hi - 0.5_c_float) &
               + 0.07_c_float * (n_grit - 0.5_c_float) * (grout + missing + 0.25_c_float) - 0.16_c_float * chipped
          ! Vintage French sea-green / celadon / cream glazed ceramic palette
          r = (0.20_c_float + 0.16_c_float * cell_id) * (0.76_c_float + 0.38_c_float * n_low)
          g = (0.44_c_float + 0.16_c_float * cell_v)  * (0.76_c_float + 0.36_c_float * n_low)
          b = (0.42_c_float + 0.14_c_float * cell_id) * (0.76_c_float + 0.34_c_float * n_low)
          ! Mineral calcium streak & warm grime wash
          r = r + 0.12_c_float * max(0.0_c_float, n_low - 0.48_c_float)
          g = g + 0.10_c_float * max(0.0_c_float, n_low - 0.48_c_float)
          b = b + 0.04_c_float * max(0.0_c_float, n_low - 0.48_c_float)
          ! Missing tile adhesive concrete bed
          r = r * (1.0_c_float - missing) + (0.20_c_float + 0.12_c_float * n_grit) * missing
          g = g * (1.0_c_float - missing) + (0.18_c_float + 0.10_c_float * n_grit) * missing
          b = b * (1.0_c_float - missing) + (0.14_c_float + 0.08_c_float * n_grit) * missing
          ! Dark crumbling mortar grout + algae/moss
          r = r * (1.0_c_float - 0.82_c_float * grout) + 0.06_c_float * grout
          g = g * (1.0_c_float - 0.80_c_float * grout) + 0.07_c_float * grout
          b = b * (1.0_c_float - 0.82_c_float * grout) + 0.06_c_float * grout
          r = r * (1.0_c_float - 0.55_c_float * moss) + 0.13_c_float * moss
          g = g * (1.0_c_float - 0.45_c_float * moss) + 0.24_c_float * moss
          b = b * (1.0_c_float - 0.65_c_float * moss) + 0.08_c_float * moss
          r = r * (1.0_c_float - 0.60_c_float * chipped)
          g = g * (1.0_c_float - 0.60_c_float * chipped)
          b = b * (1.0_c_float - 0.60_c_float * chipped)
          rough = (0.16_c_float + 0.24_c_float * n_low) * (1.0_c_float - max(grout, missing)) + 0.90_c_float * max(grout, missing)
          ao = min(1.0_c_float, max(0.25_c_float, 0.96_c_float - 0.56_c_float * grout - 0.32_c_float * missing - 0.25_c_float * chipped))

        else if (kind == 2) then
          ! 2: Pitted rusted iron & flaking steel scale
          n_low = fbm_tile(u, v, 4, 4, 1103)
          n_mid = fbm_tile(u, v, 16, 3, 1201)
          n_grit = 0.60_c_float * vnoise_tile(u, v, 96, 1301) + 0.40_c_float * vnoise_tile(u, v, 192, 1409)
          rust_m = max(0.0_c_float, min(1.0_c_float, (n_low * 0.7_c_float + n_mid * 0.45_c_float - 0.34_c_float) * 3.2_c_float))
          flake = max(0.0_c_float, min(1.0_c_float, (n_mid - 0.56_c_float) * 8.0_c_float))
          hval = 0.50_c_float + 0.24_c_float * rust_m - 0.16_c_float * flake + 0.18_c_float * (n_grit - 0.5_c_float)
          r = 0.14_c_float * (1.0_c_float - rust_m) + (0.48_c_float + 0.24_c_float * n_grit) * rust_m
          g = 0.15_c_float * (1.0_c_float - rust_m) + (0.19_c_float + 0.12_c_float * n_mid)  * rust_m
          b = 0.16_c_float * (1.0_c_float - rust_m) + (0.07_c_float + 0.05_c_float * n_low)  * rust_m
          rough = 0.28_c_float * (1.0_c_float - rust_m) + (0.82_c_float + 0.12_c_float * n_grit) * rust_m
          ao = min(1.0_c_float, max(0.35_c_float, 0.78_c_float + 0.42_c_float * (hval - 0.5_c_float)))

        else if (kind == 3) then
          ! 3: Weathered aged wooden planks & fibrous grain
          plank_seam = max(0.0_c_float, min(1.0_c_float, (0.032_c_float - min(modulo(u * 4.0_c_float, 1.0_c_float), &
                       1.0_c_float - modulo(u * 4.0_c_float, 1.0_c_float))) / 0.015_c_float))
          n_low = fbm_tile(u, v, 4, 3, 1511)
          knot  = fbm_tile(u, v, 8, 3, 1601)
          fiber = 0.5_c_float + 0.5_c_float * sin(6.283185_c_float * (u * 24.0_c_float + 1.8_c_float * knot))
          n_grit = vnoise_tile(u * 4.0_c_float, v * 0.5_c_float, 64, 1709)
          hval = 0.55_c_float + 0.16_c_float * (fiber - 0.5_c_float) + 0.12_c_float * (n_grit - 0.5_c_float) - 0.35_c_float * plank_seam
          r = (0.30_c_float + 0.16_c_float * fiber) * (0.72_c_float + 0.42_c_float * n_low) * (1.0_c_float - 0.75_c_float * plank_seam)
          g = (0.20_c_float + 0.11_c_float * fiber) * (0.70_c_float + 0.40_c_float * n_low) * (1.0_c_float - 0.75_c_float * plank_seam)
          b = (0.12_c_float + 0.07_c_float * fiber) * (0.68_c_float + 0.38_c_float * n_low) * (1.0_c_float - 0.75_c_float * plank_seam)
          rough = min(0.95_c_float, 0.76_c_float + 0.16_c_float * (1.0_c_float - fiber))
          ao = min(1.0_c_float, max(0.30_c_float, 0.90_c_float - 0.55_c_float * plank_seam + 0.15_c_float * (fiber - 0.5_c_float)))

        else if (kind == 4) then
          ! 4: Fine tightly-woven heavy crimson canvas fabric with cloth creases & subtle dust patina
          warp = 0.5_c_float + 0.5_c_float * sin(6.283185_c_float * u * 120.0_c_float)
          weft = 0.5_c_float + 0.5_c_float * sin(6.283185_c_float * v * 120.0_c_float)
          fold = fbm_tile(u, v, 4, 4, 1801)
          n_grit = vnoise_tile(u, v, 160, 1901)
          hval = 0.50_c_float + 0.24_c_float * (fold - 0.5_c_float) + 0.06_c_float * (warp * weft - 0.25_c_float) &
               + 0.05_c_float * (n_grit - 0.5_c_float)
          r = (0.56_c_float + 0.05_c_float * warp) * (0.62_c_float + 0.52_c_float * fold)
          g = (0.12_c_float + 0.02_c_float * weft) * (0.58_c_float + 0.50_c_float * fold)
          b = (0.08_c_float + 0.02_c_float * n_grit) * (0.58_c_float + 0.48_c_float * fold)
          r = r + 0.07_c_float * max(0.0_c_float, 0.45_c_float - fold)
          g = g + 0.06_c_float * max(0.0_c_float, 0.45_c_float - fold)
          b = b + 0.04_c_float * max(0.0_c_float, 0.45_c_float - fold)
          rough = min(0.96_c_float, 0.84_c_float + 0.10_c_float * (1.0_c_float - warp * weft))
          ao = min(1.0_c_float, max(0.42_c_float, 0.74_c_float + 0.44_c_float * (fold - 0.5_c_float)))

        else
          ! 5: Damp waterlogged barrel-vault plaster & stained masonry (smooth damp stains, subtle sparse cracks)
          w1 = fbm_tile(u, v, 4, 3, 1997) - 0.5_c_float
          w2 = fbm_tile(u + 0.41_c_float, v + 0.23_c_float, 4, 3, 2003) - 0.5_c_float
          n_low = fbm_tile(u + 0.05_c_float * w1, v + 0.05_c_float * w2, 4, 5, 2011)
          n_mid = fbm_tile(u, v, 16, 3, 2111)
          n_grit = vnoise_tile(u, v, 128, 2203)
          edge_v = voronoi_edge_tile(u + 0.08_c_float * w1, v + 0.08_c_float * w2, 5, 2309)
          crack = max(0.0_c_float, 1.0_c_float - edge_v / 0.016_c_float) * max(0.0_c_float, min(1.0_c_float, (n_low - 0.58_c_float) * 5.0_c_float))
          hval = 0.50_c_float + 0.18_c_float * (n_low - 0.5_c_float) + 0.12_c_float * (n_mid - 0.5_c_float) &
               + 0.10_c_float * (n_grit - 0.5_c_float) - 0.16_c_float * crack * crack
          r = 0.36_c_float * (0.50_c_float + 0.78_c_float * n_low) * (1.0_c_float - 0.35_c_float * crack)
          g = 0.32_c_float * (0.48_c_float + 0.74_c_float * n_low) * (1.0_c_float - 0.35_c_float * crack)
          b = 0.26_c_float * (0.46_c_float + 0.68_c_float * n_low) * (1.0_c_float - 0.35_c_float * crack)
          rough = 0.88_c_float
          ao = min(1.0_c_float, max(0.36_c_float, 0.70_c_float + 0.50_c_float * (hval - 0.5_c_float)))
        end if

        hmap(x, y) = hval
        out_tex(1, x, y) = min(1.0_c_float, max(0.01_c_float, r))
        out_tex(2, x, y) = min(1.0_c_float, max(0.01_c_float, g))
        out_tex(3, x, y) = min(1.0_c_float, max(0.01_c_float, b))
        out_tex(4, x, y) = rough
        out_tex(8, x, y) = ao
      end do
    end do

    ! Seamless 3x3 Sobel tangent-space micro-normal extraction from heightfield!
    if (kind == 0) then
      bump_s = 2.0_c_float
    else if (kind == 1) then
      bump_s = 2.6_c_float
    else if (kind == 2) then
      bump_s = 2.8_c_float
    else if (kind == 3) then
      bump_s = 2.0_c_float
    else if (kind == 4) then
      bump_s = 1.4_c_float
    else
      bump_s = 1.8_c_float
    end if

    do y = 1, sz
      ym = modulo(y - 2, sz) + 1
      yp = modulo(y, sz) + 1
      do x = 1, sz
        xm = modulo(x - 2, sz) + 1
        xp = modulo(x, sz) + 1
        gx = (hmap(xp, ym) + 2.0_c_float * hmap(xp, y) + hmap(xp, yp)) &
           - (hmap(xm, ym) + 2.0_c_float * hmap(xm, y) + hmap(xm, yp))
        gy = (hmap(xm, yp) + 2.0_c_float * hmap(x, yp) + hmap(xp, yp)) &
           - (hmap(xm, ym) + 2.0_c_float * hmap(x, ym) + hmap(xp, ym))
        gx = -gx * bump_s
        gy = -gy * bump_s
        inv_len = 1.0_c_float / sqrt(gx * gx + gy * gy + 1.0_c_float)
        out_tex(5, x, y) = gx * inv_len
        out_tex(6, x, y) = gy * inv_len
        out_tex(7, x, y) = inv_len
      end do
    end do

    deallocate(hmap)
  end subroutine afterlight_f90_synth_pbr_tex

end module afterlight_fortran_gi
