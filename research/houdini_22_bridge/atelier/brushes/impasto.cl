// SPDX-License-Identifier: MIT
@KERNEL
{
    float4 sample = @src;
    float scale = (float)@src.yres / BRUSH_ROWS;
    float2 xy = convert_float2(@ixy)+.5f;
    float2 p = xy/scale;
    float value = luminance_of(sample.xyz);
    float2 field = p / 2.21f;
    int2 tile = convert_int2(floor(field));
    float highest = .0f;
    float copper = 0.f;
    float skim = 0.f;
    for(int j=-3;j<=3;j++)
    for(int i=-3;i<=3;i++)
    {
        int2 id = tile+(int2)(i,j);
        float2 seed = (float2)(pigment_hash(id,199),pigment_hash(id,689));
        float2 center = convert_float2(id)+seed;
        float2 delta = field-center;
        if(dot(delta,delta)>13.f) continue;
        float2 q = clamp(center*(2.21f*scale),1.51f,convert_float2(@src.res)-1.51f);
        float2 dx = (float2)(2.f*scale,0.f);
        float3 base = @src.bufferSample(brush_tap(clamp(q,1.51f,convert_float2(@src.res)-1.51f))).xyz;
        float3 gx = @src.bufferSample(brush_tap(clamp(q+dx,1.51f,convert_float2(@src.res)-1.51f))).xyz - @src.bufferSample(brush_tap(clamp(q-dx,1.51f,convert_float2(@src.res)-1.51f))).xyz;
        float3 gy = @src.bufferSample(brush_tap(clamp(q+dx.yx,1.51f,convert_float2(@src.res)-1.51f))).xyz - @src.bufferSample(brush_tap(clamp(q-dx.yx,1.51f,convert_float2(@src.res)-1.51f))).xyz;
        float2 g = (float2)(luminance_of(gx),luminance_of(gy));
        float phi = atan2(-g.x,g.y);
        // Dashes turn together within a patch, curling round local forms.
        float wave = -.14f+2.89f*grain(center*.106f)+3.23f*grain(center*.031f);
        float angle = mix(wave,phi,smoothstep(.026f,.115f,length(g)))+.42f*(seed.y-.5f);
        float2 dir = (float2)(cos(angle),sin(angle));
        float v = dot(delta,dir) / (.86f+2.23f*seed.x*seed.x);
        float u = (delta.x*dir.y-delta.y*dir.x+.17f*v*v-.052f*v)
                   / (.339f+.526f*pigment_hash(id,432));
        if(fabs(v)>1.f||fabs(u)>1.f) continue;
        float strand = sin(9.f*u+seed.x*7.f+.7f*v);
        float inside = smoothstep(-.29f,.49f,1.f-u*u-v*v+.12f*strand);
        float press=pigment_hash(id,416);
        float weight=inside*press;
        if(weight>highest){
            float body = (1.f-smoothstep(.01f,.91f,u*u+.33f*v*v));
            float edge = sin((u+.27f)*4.2f)*(.63f+.58f*body);
            float tone = pigment_hash(id,72)-.47f;
            float light = dot((float2)(.75f,.75f),dir);
            float raised = mix(.55f,1.f,smoothstep(.11f,.68f,value));
            copper = inside * raised * (edge*(.56f+.49f*light)+.21f*strand+1.36f*tone) *
                                  (.008f+.052f*press*press*press);
            skim=clamp(luminance_of(base)-value,-.074f,.074f)*inside* .29f;
            highest=weight;
        }
    }
    float daub = smoothstep(.18f,.38f,grain(.107f*p)+.22f*grain(.216f*p));
    float3 c = sample.xyz+(copper*.589f+skim)*(.2f+.71f*sample.w)*tooth_gain(sample);
    float tint=grain(p*.12f+.29f*grain(p*.06f))+.54f*grain(p*.36f);
    c+=.018f*sample.w*(daub-.22f);
    c+=sample.w*smoothstep(.19f,.44f,value)*tint*(float3)(.029f,-.003f,-.032f);
    float3 material=@medium;
    c=mix(c,sample.xyz,material.x*(.273f+.51f*material.y)+.843f*(@weave).z);
    @dst.set((float4)(c,sample.w));
}
