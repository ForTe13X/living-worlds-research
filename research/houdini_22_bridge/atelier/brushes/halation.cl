// Separable diffusion in scene-linear light, with a compact core and a
// much wider tail. Suppress bright path outliers before filtering.
@KERNEL
{
    float2 xy = convert_float2(@ixy);
    float2 extent = convert_float2(@src.res);
    float2 stride = (float2)(AXIS)*(extent.y/1080.f);
    float3 result = 0.f;
    float weights = 0.f;
    for (int i=-26; i<=26; ++i) {
        float d = (float)i/26.f;
        float at = d*(20.f+98.f*d*d);
        float weight = (1.f+14.7f*d*d)*(exp(-at*at*.0137f)+.073f*exp(-at*at*.000416f));
        float3 raw = @src.bufferSample(clamp(xy+stride*at,0.f,extent-1.f)).xyz;
        if (EXTRACT) {
            float lum = luminance_of(raw);
            raw *= smoothstep(.26f,1.27f,lum)*fmin(1.f,5.7f/fmax(lum,.001f));
        }
        result += weight*raw;
        weights += weight;
    }
    @dst.set((float4)(result/weights,1.f));
}
