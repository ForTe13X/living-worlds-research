// SPDX-License-Identifier: MIT
@KERNEL
{
    // Ghosts of long preliminary charcoal arcs on bare or broken paper.
    // Use the real outlines and a loosely spaced pencil field. The arcs
    // travel into the ground a little farther than the dry brush.
    float4 src = @src;
    float scale = (float)@src.yres/BRUSH_ROWS;
    float2 xy = convert_float2(@ixy)+.5f;
    float2 p = xy/scale;
    float2 offset=(float2)(SHEET_OFFSET,0.f);
    float2 stop = convert_float2(@src.res)-1.51f;
    float3 rgb = src.xyz;
    if(src.w<.99f) {
        float2 uv = (p+offset)/42.f;
        int2 cell = convert_int2(floor(uv));
        float pen=0.f;
        for(int j=-2;j<=2;j++)
        for(int i=-2;i<=2;i++){
            int2 id=cell+(int2)(i,j);
            float seed=pigment_hash(id,67836);
            if(seed<.43f) continue;
            float2 ctr=convert_float2(id)+(float2)(pigment_hash(id,4328),pigment_hash(id,4639));
            float2 d=uv-ctr;
            if(dot(d,d)>4.1f) continue;
            float2 q=(ctr*42.f-offset)*scale;
            float2 dx=(float2)(29.f*scale,0.f);
            float gx=@src.bufferSample(brush_tap(clamp(q+dx,1.51f,stop))).w-@src.bufferSample(brush_tap(clamp(q-dx,1.51f,stop))).w;
            float gy=@src.bufferSample(brush_tap(clamp(q+dx.yx,1.51f,stop))).w-@src.bufferSample(brush_tap(clamp(q-dx.yx,1.51f,stop))).w;
            float2 g=(float2)(gx,gy);
            float2 tangent=(float2)(gy,-gx)/fmax(.002f,length(g));
            float2 pencil=turn((float2)(1.f,0.f),.096f+1.22f*pigment_hash(id,4327));
            if(dot(tangent,pencil)<0.f) tangent=-tangent;
            pencil=turn(mix(pencil,tangent,smoothstep(.12f,.51f,length(g))),(seed-.5f)*.41f);
            float u=dot(d,pencil);
            float v=d.x*pencil.y-d.y*pencil.x;
            float run=.345f+1.26f*pigment_hash(id,5674);
            float warp=.18f+.57f*(pigment_hash(id,8426)-.5f);
            float jitter=grain((p+offset)*.23f);
            float trace=v*42.f+u*u*warp*19.f+jitter*.63f;
            float slip=1.17f+1.58f*pigment_hash(id,8726)+3.81f*u;
            float width=.4f+.49f*pigment_hash(id,44);
            float thin=1.f-smoothstep(.04f,width,fabs(trace));
            thin+=.47f*(1.f-smoothstep(.01f,.81f,fabs(trace-slip)));
            float pressure=.432f+grain((p+offset)*.29f)+.39f*grain((p+offset)*.059f);
            pen+=thin*fmax(0.f,pressure)*(1.f-smoothstep(.33f*run,run,fabs(u)))*seed;
        }
        rgb-=pen*(1.f-src.w)*(float3)(.34f,.291f,.238f);
    }
    @dst.set((float4)(rgb,src.w));
}
