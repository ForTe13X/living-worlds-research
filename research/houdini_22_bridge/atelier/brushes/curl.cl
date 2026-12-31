// SPDX-License-Identifier: MIT
// The render stores axial vectors with image y down. At a crossing,
// sample integration cancels perpendicular vectors instead of inventing
// a new stroke between them. COPs use a bottom-left origin.
inline float2 direction_of(float3 moment) {
    return (float2)(2.f*moment.x-moment.z, moment.z-2.f*moment.y);
}

@KERNEL
{
    float4 c=@src;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 pixel=convert_float2(@ixy)+.5f;
    float3 brush=@tuft;
    float2 axis=direction_of(brush);
    float visibility=smoothstep(.18f,.87f,length(axis));
    if(visibility<=0.f) { @dst.set(c); return; }
    axis/=fmax(length(axis),.001f);
    float2 high=convert_float2(@src.res)-1.51f;
    float2 p=pixel/scale;
    float value=luminance_of(c.xyz);
    float gloss=smoothstep(.146f,.641f,value);
    // Multiple overlapping flat marks with a separately visible bevel.
    // Sample direction and hue where each brush touches down so that its
    // bristles remain coherent through both value and hue transitions.
    float2 tile=p/5.13f;
    int2 cell=convert_int2(floor(tile));
    float total=0.f, highest=0.f;
    float3 pigments=(float3)(0.f);
    float3 sharp=(float3)(0.f);
    for(int i=-3;i<=3;++i)
    for(int j=-3;j<=3;++j){
        int2 id=cell+(int2)(i,j);
        float2 seed=(float2)(pigment_hash(id,511),pigment_hash(id,544));
        float2 center=convert_float2(id)+seed;
        float2 delta=(tile-center)*5.13f;
        if(dot(delta,delta)>217.f) continue;
        float2 uv=clamp(center*(5.13f*scale),1.51f,high);
        float2 projected=direction_of(@tuft.bufferSample(brush_tap(uv)));
        float aligned=dot(projected,axis);
        if(aligned<.14f) continue;
        float angle=.5f*atan2(projected.y,projected.x)+.084f*(seed.y-.5f);
        float2 t=(float2)(cos(angle),sin(angle));
        float2 n=(float2)(-t.y,t.x);
        float r=dot(delta,t);
        float x=r/(5.73f+8.41f*pigment_hash(id,653));
        if(fabs(x)>1.f)continue;
        float y=dot(delta,n)+r*r*.016f*(seed.x-.5f);
        float key=pigment_hash(id,87);
        float width=.79f+2.24f*key;
        float lane=y/width;
        float feather=grain((float2)(r*.108f,y*1.13f)+seed*211.f);
        float tip=1.f-x*x-lane*lane;
        float weight=smoothstep(-.33f,.24f,tip+.257f*feather)*smoothstep(.17f,.87f,aligned);
        if(weight<.002f)continue;
        float3 stroke=@src.bufferSample(brush_tap(uv)).xyz;
        float3 remit=clamp(stroke-c.xyz,-.137f,.147f);
        float tail=dot(n,(float2)(-.7071f,.7071f));
        float rim=exp(-43.f*(tip-.091f)*(tip-.091f));
        float slub=pigment_hash(id,725)-.57f;
        float film=.113f*feather+.102f*slub+.209f*rim*lane*tail;
        float3 ochre=mix((float3)(1.f,.754f,.467f),(float3)(1.f,.932f,.726f),gloss);
        float3 tone=film*(.49f+.77f*gloss)*ochre;
        float pressure=.284f+.81f*pigment_hash(id,811);
        weight*=pressure;
        pigments+=weight*(.51f*remit+tone);
        total+=weight;
        if(weight>highest){
            sharp=tone+.182f*remit;
            highest=weight;
        }
    }
    // The winning tip switches at a crossing. In motion, use more of
    // the continuous weighted stroke to avoid isolated bright pinpoints.
#ifdef FULL_FRAME
    float3 mixpaint=.83f*pigments/(.38f+total)+.181f*highest*sharp;
#else
    float3 mixpaint=pigments/(.38f+total)+.657f*highest*sharp;
#endif
    c.xyz+=visibility*mixpaint;
    @dst.set((float4)(clamp(c.xyz,0.f,1.f),c.w));
}
