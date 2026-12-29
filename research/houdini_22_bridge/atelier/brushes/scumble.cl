// SPDX-License-Identifier: MIT
@KERNEL
{
    // Tackier deposits, with one light edge, a dark return and loose hairs.
    // Compare neighbouring wet values before picking up paint. This keeps
    // the sclera and highlights intact when a stroke crosses an eyelash.
    float4 src = @src;
    float scale = (float)@src.yres/BRUSH_ROWS;
    float2 xy = convert_float2(@ixy)+.5f;
    float2 p = xy/scale;
    float2 stop = convert_float2(@src.res)-1.51f;
    float l = luminance_of(src.xyz);
#ifdef FULL_FRAME
    float cloth = (.31f*(@weave).x+.19f*(@weave).y)*src.w*textile_tooth(src);
#else
    float cloth = (1.f-smoothstep(209.f,369.f,p.y))*src.w*textile_tooth(src);
#endif
    float3 ink = (float3)(0.f);
    float wet = 0.f;
    for(int band=0; band<2; band++) {
        float pitch = band==0 ? 4.81f : 2.56f;
        float2 field = p/pitch;
        int2 tile = convert_int2(floor(field));
        for(int j=-2;j<=2;j++)
        for(int i=-2;i<=2;i++) {
            int2 id=tile+(int2)(i,j);
            int k=886+71*band;
            float pres=pigment_hash(id,k);
            if(pres<.21f) continue;
            float2 center=convert_float2(id)+(float2)(pigment_hash(id,k+1),pigment_hash(id,k+2));
            float2 d=field-center;
            if(dot(d,d)>5.2f) continue;
            float2 q=center*(pitch*scale);
            float2 dx=(float2)(pitch*scale*.8f,0.f);
            float4 base=@src.bufferSample(brush_tap(clamp(q,1.51f,stop)));
            float3 gx=@src.bufferSample(brush_tap(clamp(q+dx,1.51f,stop))).xyz-@src.bufferSample(brush_tap(clamp(q-dx,1.51f,stop))).xyz;
            float3 gy=@src.bufferSample(brush_tap(clamp(q+dx.yx,1.51f,stop))).xyz-@src.bufferSample(brush_tap(clamp(q-dx.yx,1.51f,stop))).xyz;
            float2 grad=(float2)(luminance_of(gx),luminance_of(gy));
            float2 ref=center*pitch;
            float phi=.56f+2.9f*grain(ref*.013f)+1.49f*grain(ref*.048f);
            float2 sweep=(float2)(cos(phi),sin(phi));
            float2 brush=(float2)(grad.y,-grad.x);
            if(dot(brush,sweep)<0.f) brush=-brush;
            float2 tangent=normalize(.067f*sweep+brush);
            tangent=turn(tangent,(pigment_hash(id,k+3)-.5f)*.51f);
            float u=dot(d,tangent)/(.58f+1.51f*pigment_hash(id,k+6));
            float v=(d.x*tangent.y-d.y*tangent.x-.12f*u*u)/(.19f+.325f*pigment_hash(id,k+4));
            if(fabs(u)>1.24f||fabs(v)>1.2f) continue;
            float hair=grain((float2)(u*.82f+center.x,v*5.2f+center.y));
            float rim=1.f-fabs(v-.079f*hair)-.184f*fabs(u);
            float cut=1.f-fabs(u+.21f*v)+.26f*hair-.15f*fabs(v);
            float cover=smoothstep(-.05f,.21f,cut)*smoothstep(-.12f,.15f,rim);
            float height=smoothstep(.014f,.174f,rim)*(1.f-smoothstep(.18f,.44f,rim));
            float shadow=smoothstep(-.24f,-.08f,rim)*(1.f-smoothstep(-.08f,.14f,rim));
            float gleam=(height-.59f*shadow)*smoothstep(-.21f,.38f,cut);
            float side=v*(tangent.x+tangent.y);
            float3 diff=base.xyz-src.xyz;
            float pickup=exp(-22.f*dot(diff,diff));
            float temper=pigment_hash(id,k+7)-.496f;
            float raised=gleam*(.145f+.638f*clamp(side,-.9f,1.f))+.18f*hair*cover;
            float strength=pres*pres*pickup*(.221f+.572f*smoothstep(.14f,.61f,l)+.57f*cloth);
            float3 stain=temper*(float3)(.089f,.021f,-.036f)+.097f*temper;
            ink+=(raised*.142f+cover*(stain+.48f*diff))*strength;
            wet+=cover*strength;
        }
    }
    float3 material=@medium;
    float3 paint=src.xyz+ink*(1.f-(.438f+.41f*material.y)*material.x)/(.81f+.41f*wet)*src.w*(1.f-.858f*(@weave).z);
    @dst.set((float4)(paint,src.w));
}
