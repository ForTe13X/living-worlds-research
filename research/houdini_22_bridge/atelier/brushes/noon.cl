// SPDX-License-Identifier: MIT
// Day exterior. Keep detail in the shadows, especially hair against the
// foliage. Roll the corners into cooler colour without dulling the vermilion.
@KERNEL
{
    float4 src = @src;
    float2 xy = convert_float2(@ixy) + .5f;
    float2 p = 2.f*xy/convert_float2(@src.res) - 1.f;
    float2 u = p*(float2)(1.f, .846f) + (float2)(.023f,-.049f);
    float l = luminance_of(src.xyz);
    float3 medium = clamp(@medium.xyz+@weave.xyz,0.f,1.f);
    float portrait = clamp(medium.x+medium.y+medium.z,0.f,1.f);
    float shade = 1.f-smoothstep(.184f,.618f,l);
    float deep = smoothstep(.056f,.214f,l);
    float border = smoothstep(.063f,1.633f,dot(u,u));
    float3 colour = src.xyz;
    colour += shade*(float3)(-.011f,-.002f,.018f)*(.42f+.58f*deep);
    colour *= 1.f-(.139f-.053f*portrait)*border;
    colour += (.037f-.014f*portrait) * (l-.431f) * (float3)(1.04f,1.0f,.865f);
    // A small amber lift on open skin leaves the corneal returns clean.
    float skin = @medium.x*(1.f-smoothstep(.54f,.779f,l))*deep;
    colour += (float3)(.015f,.009f,.006f)*skin;
    colour += .0082f*border*shade*(float3)(.037f,.276f,.736f);
    @dst.set((float4)(clamp(colour,0.f,1.f),src.w));
}
