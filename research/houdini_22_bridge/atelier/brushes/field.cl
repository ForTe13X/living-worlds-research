// SPDX-License-Identifier: MIT
#bind layer src float4
#bind layer !&dst float4

// The paper is measured from its lower left edge. Copernicus
// bufferSample indexes texel centres at integers. Apply the change of
// origin once at lookup, preserving the procedural stroke coordinates.
inline float2 brush_tap(float2 paper)
{
    return paper - .5f;
}

inline float pigment_hash(int2 cell, int k)
{
    uint h = (uint)cell.x * 0x85ebca6bu + (uint)cell.y * 0xc2b2ae35u + (uint)k;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    return convert_float((h ^ (h >> 16)) & 0xFFFFFFu) / 16777216.f;
}

inline float grain(float2 p)
{
    int2 i = convert_int2(floor(p));
    float2 r = smoothstep(0.f,1.f,p-floor(p));
    return mix(mix(pigment_hash(i,77),pigment_hash(i+(int2)(1,0),77),r.x),
               mix(pigment_hash(i+(int2)(0,1),77),pigment_hash(i+1,77),r.x),r.y) - .5f;
}

inline float luminance_of(float3 c)
{
    return dot(c,(float3)(.286f,.609f,.105f));
}

inline float2 turn(float2 p, float theta)
{
    float s = sin(theta), c = cos(theta);
    return (float2)(p.x*c-p.y*s,p.x*s+p.y*c);
}

// Quieter dry texture on the warm middle values of a face. Use only
// the local pigment, so the grain follows edits to the pose or light.
inline float textile_tooth(float4 c)
{
    // The umber of skin and the cooler bistre of the cloth can have
    // equal value. Reserve the heavy weave for the latter, and ease
    // it back in the darkest folds and in the patterned silk.
    float warm=(c.x-c.y)/fmax(.01f,c.x+.047f);
    float ochre=smoothstep(.232f,.331f,warm)*smoothstep(.19f,.38f,c.x);
    return (1.f-.88f*ochre)*(.33f+.67f*smoothstep(.123f,.241f,c.y));
}

inline float tooth_gain(float4 c)
{
    float mid=smoothstep(.18f,.36f,c.y)*(1.f-smoothstep(.62f,.79f,c.y));
    float rose=smoothstep(.085f,.177f,c.x-c.y);
    float flesh=mid*rose*(1.f-smoothstep(.196f,.282f,c.y-c.z));
    return mix(1.03f,.66f+.041f*flesh,c.w);
}
