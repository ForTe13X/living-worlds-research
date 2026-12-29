// In a partly transparent edge, the colour is a weighted
// sum of near and distant radiance. The world-position
// moment carries the same mixing weight. Fit the local
// affine relation, keeping real changes in transmission.
float span0 = mean_z - @axial;
float3 local_p = eye + (point - eye) * (@axial / mean_z) - @nape;
float3 head_p = fabs((float3)(dot(local_p, @head_x), dot(local_p, @head_y), dot(local_p, @head_z)));
float feather = 1.f - smoothstep(.94f, 1.12f, fmax(head_p.x, fmax(head_p.y, head_p.z)));
float gate = feather * smoothstep(.045f, .159f, span0) *
             (1.f - smoothstep(.142f, .31f, peak));
if (gate > 0.f) {
    float support = 1.f;
    float dz_sum = 0.f, variance = 0.f;
    float3 ink = support * colour;
    float3 cross_moment = 0.f;
    float3 forward = normalize(@forward);
    for (int j = -2; j <= 2; j++)
        for (int i = -2; i <= 2; i++) {
            if (!i && !j)
                continue;
            float2 r = (float2)(i, j);
            float2 q = clamp(centre + r, 0.f, edge);
            float front = @axial.bufferSample(q);
            float z = dot(@scene.bufferSample(q) - eye, forward) - front;
            float3 rgb = fmax(@src.bufferSample(q).xyz, 0.f);
            float brightest = fmax(rgb.x, fmax(rgb.y, rgb.z));
            float shift = z - span0;
            float w = exp(-.343f * dot(r, r));
            w *= 1.f - smoothstep(.027f, .083f, fabs(front - @axial));
            w *= 1.f - smoothstep(.228f, .497f, brightest);
            w *= 1.f - smoothstep(3.1f, 8.1f, fabs(shift));
            support += w;
            dz_sum += w * shift;
            variance += w * shift * shift;
            cross_moment += w * shift * rgb;
            ink += w * rgb;
        }
    float3 mean = ink / support;
    float centre_offset = dz_sum / support;
    // A deep roof, trees and sky can all lie behind the
    // same curl. Give the depth moment less influence
    // when the local fit spans several background layers.
    float spread = fmax(0.f, variance - dz_sum * centre_offset);
    float uncertainty = .085f + 1.29f * smoothstep(.53f, 4.08f, spread / support);
    float weight = uncertainty * support + spread;
    float3 slope = (cross_moment - mean * dz_sum) / weight;
    float3 estimate = fmax(.001f, mean - centre_offset * slope);
    float damp = smoothstep(1.41f, 3.68f, support) *
                 clamp(@glints, 0.f, 1.f);
    colour = mix(colour, estimate, gate * damp * .896f);
}
