// Thin, illuminated air above a wet stone path. World coordinates in metres.
#bind layer scene float3
#bind layer axial float
#bind parm forward float3
#bind parm separation float
#bind layer shadow float3
#bind parm eye float3
#bind parm fog float
#bind parm sun float
#bind parm rays float
#bind parm clarity float
#bind parm glints float
#bind parm mixed_glints float
// NAPE_VECTORS

@KERNEL
{
    float3 eye = @eye;
    float3 point = @scene;
    float3 colour = fmax(@src.xyz, 0.f);
    if (@mixed_glints > 0.f) {
        // A sampled edge may carry a near axial hit and light from a much
        // farther layer. Keep coherent lines, bright detail and solid surfaces.
        float mean_z = dot(point - eye, normalize(@forward));
        if (@glints > 0.f && @axial > .1f && mean_z - @axial > .014f) {
            float last_front = @axial;
            // bufferSample measures coordinates from the first texel centre.
            float2 centre = convert_float2(@ixy);
            float2 edge = convert_float2(@src.res) - 1.f;
            float first = 0.f, second = 0.f, sum = 0.f;
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    if (!i && !j)
                        continue;
                    float2 q = clamp(centre + (float2)(i, j), 0.f, edge);
                    last_front = fmax(last_front, @axial.bufferSample(q));
                    float3 rgb = fmax(@src.bufferSample(q).xyz, 0.f);
                    float value = fmax(rgb.x, fmax(rgb.y, rgb.z));
                    second = fmax(second, fmin(first, value));
                    first = fmax(first, value);
                    sum += value;
                }
            }
            // A sloping surface can explain a large central depth spread.
            // Only count light beyond every nearby first hit.
            float mixed = smoothstep(.014f, .030f, mean_z - last_front);
            float peak = fmax(colour.x, fmax(colour.y, colour.z));
            float dark = (1.f - smoothstep(.043f, .096f, second)) *
                         (1.f - smoothstep(.155f, .300f, peak));
            float lone = smoothstep(1.25f * second + .005f, 1.85f * second + .008f, peak);
            lone *= smoothstep(1.10f * first + .003f, 1.48f * first + .006f, peak);
            float base = fmax(.65f * second, (sum - first) / 7.f);
            float limit = mix(second, base, .7f);
            float rolloff = clamp(@glints, 0.f, 1.f) * mixed * dark * lone;
            colour *= 1.f - rolloff * fmax(0.f, peak - limit) / fmax(peak, .0001f);
            // NAPE_FILTER
        }
    } else if (@glints > 0.f) {
        // Hold the glints on a thin line when two neighbours support them.
        // An isolated bright sample has no such support in the raw plate.
        float2 centre = convert_float2(@ixy);
        float2 edge = convert_float2(@src.res) - 1.f;
        float first = 0.f, second = 0.f;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                if (!i && !j)
                    continue;
                float2 q = clamp(centre + (float2)(i, j), 0.f, edge);
                float3 rgb = @src.bufferSample(q).xyz;
                float value = fmax(rgb.x, fmax(rgb.y, rgb.z));
                second = fmax(second, fmin(first, value));
                first = fmax(first, value);
            }
        }
        float peak = fmax(colour.x, fmax(colour.y, colour.z));
        float limit = 1.069f * second + .0086f;
        float rolloff =
            clamp(@glints, 0.f, 1.f) * smoothstep(limit, limit + .012f + .29f * second, peak);
        colour *= 1.f - rolloff * fmax(0.f, peak - limit) / fmax(peak, .0001f);
    }
    // Closest depth is axial, P is the filtered world position. At a
    // partially covered edge, marching to mean P lets a few background
    // samples pull the entire front surface through a bright light shaft.
    // Fit a two-depth mixture and integrate the air separately on each ray.
    float mean_t = fmax(length(point - eye), .001f);
    float3 view = (point - eye) / mean_t;
    float vz = fmax(.2f, -view.z);
    float front_t = mean_t, back_t = mean_t, fraction = 0.f;
    float cosine = fmax(.25f, dot(view, normalize(@forward)));
    float nearest = @axial / cosine;
    if (@separation > 0.f && nearest > .1f && mean_t - nearest > .04f) {
        float2 xy = convert_float2(@ixy);
        float2 bounds = convert_float2(@scene.res) - 2.f;
        float sample_width = (float)@scene.yres / 1080.f;
        float first = mean_t, second = mean_t;
        for (int i = 0; i < 12; i++) {
            float a = .52359878f * i;
            float2 ray = (float2)(cos(a), sin(a));
            for (int j = 0; j < 2; j++) {
                float2 q = clamp(xy + ray * sample_width * (2.84f + 6.12f * j), 1.f, bounds);
                float z = length(@scene.bufferSample(q) - eye);
                second = fmax(second, fmin(z, first));
                first = fmax(first, z);
            }
        }
        // Match the footprint of the denoised beauty. A moving wisp
        // can have a continuous colour but a noisy depth moment. Take
        // advice only from the same near surface at a similar colour.
        float footprint = mean_t, wt = 1.f;
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                if (!i && !j)
                    continue;
                float2 u = clamp(xy + (float2)(i, j), 0.f, convert_float2(@src.res) - 1.f);
                float dz = fabs(@axial.bufferSample(u) - @axial);
                float3 diff = (@src.bufferSample(u).xyz - @src.xyz) /
                              (.011f + .24f * fabs(@src.xyz));
                float depth = length(@scene.bufferSample(u) - eye);
                float weight = (i * j == 0 ? .751f : .456f) * exp(-1.13f * dot(diff, diff)) *
                               (1.f - smoothstep(.04f, .182f, dz)) *
                               (1.f - smoothstep(1.22f, 3.17f, fabs(depth - mean_t)));
                footprint += weight * depth;
                wt += weight;
            }
        float sample_t = clamp(footprint / wt, nearest, second);
        float span = fmax(second - nearest, .001f);
        float settle = smoothstep(.94f, 2.04f, span) * smoothstep(.04f, .184f, mean_t - nearest);
        settle *= clamp(@separation, 0.f, 1.f);
        front_t = mix(mean_t, nearest, settle);
        back_t = mix(mean_t, second, settle);
        fraction = settle > 0.f ? clamp((sample_t - nearest) / span, 0.f, 1.f) : 0.f;
    }
    float3 answer = 0.f;
    int count = fraction > .0001f && fraction < .9999f ? 2 : 1;
    for (int k = 0; k < count; k++) {
        float distance = count == 1 ? mean_t : (k == 0 ? front_t : back_t);
        float3 layer = colour;
        float3 surface = eye + view * distance;
        // Retain the silhouette of each overlapping hill. At low altitude,
        // raise the scattering coefficient above the puddles and the threshold.
        float fall = 1.f - smoothstep(.05f, 1.67f, surface.y);
        float mist = smoothstep(4.6f, 15.8f, distance);
        float depth = clamp(distance - 2.1f, 0.f, 21.7f);
        // Open the clear air nearest the lens. Preserve the depth cue
        // from the canopy, the basalt and the mountains in the distance.
        float open_air = clamp(@clarity, 0.f, 1.f);
        float sigma = .0041f - open_air * .0032f * (1.f - mist) + mist * (.0071f + .0079f * fall);
        float3 air = (float3)(.213f, .262f, .327f) * (.76f + .18f * fall);
        float3 extinction = exp(-sigma * depth * @fog * (float3)(.93f, 1.f, 1.04f));
        layer = mix(air, layer, extinction);

        // The ginkgo shadow map stores transmission through three slices of
        // the actual canopy. March from the eye only to the first visible hit.
        float near = fmax(0.f, (eye.z - 3.65f) / vz);
        float far = fmin(distance, (eye.z + 3.71f) / vz);
        float span = fmax(0.f, far - near);
        float light = 0.f;
        float2 dir = (float2)(DIRECTION);
        float3 origin = (float3)(ORIGIN);
        float jitter = pigment_hash(@ixy, 119);
        float2 extent = convert_float2(@shadow.res);
        if (span > .001f) {
            for (int i = 0; i < 52; ++i) {
                float t = near + span * (((float)i + jitter) / 52.f);
                float3 p = eye + t * view;
                float2 uv = p.xy - origin.xy - dir * (p.z - origin.z);
                // daylight.splat evaluates visibility at x+.5, y+.5 in grid space.
                float2 coord = clamp(uv / PITCH + extent * .5f - .5f, 1.f, extent - 2.f);
                float3 visible = @shadow.bufferSample(coord);
                float trans = mix(visible.x, visible.y, smoothstep(-2.54f, -.65f, p.z));
                trans = mix(trans, visible.z, smoothstep(-.71f, 2.39f, p.z));
                float2 q = uv * (float2)(1.76f, 2.03f);
                float envelope = exp(-dot(q, q) * .86f) + .082f * exp(-dot(q, q) * .266f);
                float veil = smoothstep(-3.63f, -1.90f, p.z) * (1.f - smoothstep(1.9f, 3.42f, p.z));
                light += (trans * .93f + .035f) * envelope * veil;
            }
            light *= span / 52.f;
        }
        light *= mix(.116f - .068f * open_air, 1.f, smoothstep(4.92f, 7.25f, distance));
        float phase = dot(view, normalize((float3)(-dir, -1.f)));
        float3 warmth = (float3)(1.f, .617f, .298f);
        layer += warmth * (.064f + .105f * pow(fmax(phase, 0.f), 6.f)) * light * @rays;

        answer += layer * (count == 1 ? 1.f : (k == 0 ? 1.f - fraction : fraction));
    }
    // Occlude the disc using the measured depth. The inferred far ring
    // may sit behind the sun even when the whole footprint is in front.
    float3 lamp = (float3)(-1.816f, 2.868f, -3.28f);
    float at = (eye.z - lamp.z) / vz;
    float2 q = (eye + at * view).xy - lamp.xy;
    float r2 = dot(q, q);
    float disc = 20.f * exp(-r2 * 412.f) + 3.12f * exp(-r2 * 50.f) + .64f * exp(-r2 * 3.7f);
    float behind = smoothstep(at - .45f, at + .14f, mean_t);
    float halo = .168f * exp(-r2 * 4.6f) + .034f * exp(-r2 * .79f);
    answer += (float3)(1.f, .653f, .318f) * (disc * behind + halo) * @sun;
    @dst.set((float4)(answer, 1.f));
}
