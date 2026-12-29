// SPDX-License-Identifier: MIT
@KERNEL
{
    // Gather overlapping, displaced bristle marks in display space. Direction is
    // taken from the local value gradient, so each mark follows the form.
    float4 sample = @src;
    float scale = (float)@src.yres / BRUSH_ROWS;
    float2 xy = convert_float2(@ixy)+.5f;
    float2 p = xy/scale;
    float pitch = BRUSH_SIZE;
    float2 field = p / pitch;
    int2 tile = convert_int2(floor(field));
    float3 acc = (float3)(0.f);
    float total = 0.f;
    float tooth = 0.f;
    float best = 0.f;
    for(int j=-3;j<=3;j++)
    for(int i=-3;i<=3;i++)
    {
        int2 id = tile+(int2)(i,j);
        float2 seed = (float2)(pigment_hash(id,17),pigment_hash(id,32));
        float2 center = convert_float2(id)+seed;
        float2 delta = field-center;
        if(dot(delta,delta)>11.f) continue;
        float2 q = clamp(center*(pitch*scale),1.51f,convert_float2(@src.res)-1.51f);
        float4 base = @src.bufferSample(brush_tap(clamp(q,1.51f,convert_float2(@src.res)-1.51f)));
        float2 dx = (float2)(pitch*scale,0.f);
        float3 gx = @src.bufferSample(brush_tap(clamp(q+dx,1.51f,convert_float2(@src.res)-1.51f))).xyz - @src.bufferSample(brush_tap(clamp(q-dx,1.51f,convert_float2(@src.res)-1.51f))).xyz;
        float3 gy = @src.bufferSample(brush_tap(clamp(q+dx.yx,1.51f,convert_float2(@src.res)-1.51f))).xyz - @src.bufferSample(brush_tap(clamp(q-dx.yx,1.51f,convert_float2(@src.res)-1.51f))).xyz;
        float2 grad = (float2)(luminance_of(gx),luminance_of(gy));
        float flow = .67f+2.9f*grain(q/(36.f*scale));
        float magnitude = fmin(1.f,length(grad)*10.f);
        float angle = atan2(grad.x,-grad.y);
        float2 n = mix((float2)(cos(flow),sin(flow)), (float2)(cos(angle),sin(angle)),magnitude);
        float twist = (pigment_hash(id,3)-.5f)*.57f;
        float2 dir = turn(n/fmax(.001f,length(n)),twist);
        float lengthwise = dot(delta,dir) / (1.84f + 1.23f*pigment_hash(id,4));
        float across = (delta.x*dir.y-delta.y*dir.x+.17f*lengthwise*lengthwise)
                      / (.485f+.223f*pigment_hash(id,5));
        float r = lengthwise*lengthwise + across*across;
        if(r>=1.f) continue;
        float hair = sin(22.f*across+seed.x*5.f+lengthwise*.7f);
        float ridge = smoothstep(.15f,.94f,r)*sin(12.f*r+seed.y*4.f);
        float pressure = pigment_hash(id,7);
        float blend = (1.f-smoothstep(.38f,.98f,r))*(.72f+.29f*hair);
        float3 diff = sample.xyz - base.xyz;
        float w = blend*(.09f+pressure*pressure)*exp(-19.f*dot(diff,diff));
        float tint = (pressure-.538f)*.084f+(.023f*hair+.041f*ridge);
        acc += w*(base.xyz+tint*tooth_gain(sample));
        total+=w;
        if(w>best) {
            best=w;
            tooth=(.016f*hair+.035f*ridge)*blend;
        }
    }
    float3 paint = (acc+.10f*sample.xyz)/(total+.10f);
    float3 rgb = mix(sample.xyz,paint,BRUSH_WET*(1.f-.693f*(@weave).z)*clamp(sample.w+.17f,.0f,1.f)*(1.f-.51f*smoothstep(.018f,.081f,length(paint-sample.xyz))));
    float3 surface=@medium;
    float keep=.423f*surface.x*smoothstep(.587f,.962f,surface.y);
    @dst.set((float4)(mix(rgb+tooth*sample.w*tooth_gain(sample),sample.xyz,keep),sample.w));
}
