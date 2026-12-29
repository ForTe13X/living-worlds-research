// SPDX-License-Identifier: MIT
@KERNEL
{
    // Scumble along the contour, trading the razor-sharp cut edge of the
    // shirt and the felt for the broken lay of bristles on a rough ground.
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 p=xy/scale;
    float4 center=@src;
    float2 dx=(float2)(scale*4.25f,0.f);
    float4 gx=@src.bufferSample(brush_tap(clamp(xy+dx,1.51f,convert_float2(@src.res)-1.51f)))-@src.bufferSample(brush_tap(clamp(xy-dx,1.51f,convert_float2(@src.res)-1.51f)));
    float4 gy=@src.bufferSample(brush_tap(clamp(xy+dx.yx,1.51f,convert_float2(@src.res)-1.51f)))-@src.bufferSample(brush_tap(clamp(xy-dx.yx,1.51f,convert_float2(@src.res)-1.51f)));
    float2 grad=(float2)(gx.w,gy.w);
    float2 tonal=(float2)(luminance_of(gx.xyz),luminance_of(gy.xyz));
    float edge=smoothstep(.09f,.86f,length(grad));
    float2 motion=mix(tonal,grad,edge);
    float2 tangent=(float2)(motion.y,-motion.x)/fmax(length(motion),.001f);
    float2 normal=(float2)(tangent.y,-tangent.x);
    float4 slip=(float4)(grain(p*.061f),grain(p*.242f),grain(p*.44f),grain(p*.89f));
#ifdef FULL_FRAME
    float broad=(.31f*(@weave).x+.19f*(@weave).y);
#else
    float broad=(1.f-smoothstep(186.f,346.f,p.y));
#endif
    float2 needle=turn(p+3.f*slip.xy,-.54f)*(float2)(.061f,.82f);
    float tooth=grain(needle);
    float lift=dot(slip,(float4)(.83f,.5f,.35f,.36f))+.74f*tooth;
    float alpha=edge*(.56f+.32f*broad);
    float2 gather=normal*(1.62f+7.4f*broad)*lift+tangent*(3.2f+4.5f*broad)*slip.y;
    float4 rag=@src.bufferSample(brush_tap(clamp(xy+gather*scale,1.51f,convert_float2(@src.res)-1.51f)));
    float4 paint=mix(center,rag,alpha);
    // Local light on the lip of a stroke. Darker remnants show underneath.
    float seam=smoothstep(.055f,.3f,length(tonal));
    float4 swipe=@src.bufferSample(brush_tap(clamp(xy+(1.31f*lift*normal+5.21f*slip.x*tangent)*scale,1.51f,convert_float2(@src.res)-1.51f)));
    paint.xyz+=seam*clamp(swipe.xyz-center.xyz,-.15f,.15f)*(.174f+.42f*broad);
    paint.xyz+=.036f*seam*(tooth+.38f*lift)*center.w;
    float3 m=@medium;
    paint=mix(paint,center,m.x*m.y*.76f+.877f*(@weave).z);
    @dst.set(paint);
}
