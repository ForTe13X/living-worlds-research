// SPDX-License-Identifier: MIT
// Lens data are the focus plane in metres and the blur diameter per
// sensor width at infinity. Use the mean hit to include shutter coverage.
#bind layer scene float3
#bind parm eye float3
#bind parm forward float3
#bind parm lens float3
#bind parm strength float

@KERNEL
{
    float4 raw=@src;
    float z=dot(@scene-@eye,normalize(@forward));
    float diameter=@lens.y*(float)@src.xres*fabs(1.f-@lens.x/fmax(z,.01f));
    float roll=clamp(@strength,0.f,1.f)*smoothstep(1.65f,4.72f,diameter);
    if(z<.1f || roll<.0001f) {
        @dst.set(raw);
        return;
    }
    // Opposite taps agree on a ramp. Take the middle two estimates
    // of its centre so one unusually bright tap never spreads.
    float2 centre=convert_float2(@ixy);
    float2 last=convert_float2(@src.res)-1.f;
    float wide=smoothstep(4.17f,8.68f,diameter);
    float3 high=(float3)(0.f), low=(float3)(1.e10f);
    float3 strong=high, weak=low, support=high;
    for (int i=0;i<4;i++) {
        float2 d=i==0?(float2)(1.f,0.f):i==1?(float2)(0.f,1.f):
                     i==2?(float2)(1.f,1.f):(float2)(1.f,-1.f);
        float3 a=fmax(@src.bufferSample(clamp(centre+d,0.f,last)).xyz,0.f);
        float3 b=fmax(@src.bufferSample(clamp(centre-d,0.f,last)).xyz,0.f);
        float3 candidate=.5f*(a+b);
        strong=fmax(strong,fmin(high,candidate));
        weak=fmin(weak,fmax(low,candidate));
        high=fmax(high,candidate);
        low=fmin(low,candidate);
        float3 along=fmin(a,b);
        if(wide>0.f){
            float3 c=fmax(@src.bufferSample(clamp(centre+2.f*d,0.f,last)).xyz,0.f);
            float3 e=fmax(@src.bufferSample(clamp(centre-2.f*d,0.f,last)).xyz,0.f);
            along=mix(along,fmin(along,fmin(c,e)),wide);
        }
        support=fmax(support,along);
    }
    float3 mid=.5f*(strong+weak);
    float3 spread=strong-weak;
    float3 envelope=fmax(mid+(.74f-.238f*wide)*spread,support);
    float3 base=.00083f+.045f*mid+(.376f-.101f*wide)*spread;
    // In deep shadow a cluster can raise two of the four estimates,
    // although the source is much smaller than its circle of confusion.
    // Increase the response there, retaining bright bokeh and in-focus
    // specular points at full aperture.
    float far=smoothstep(8.68f,19.f,diameter);
    float dim=1.f-smoothstep(.04f,.083f,fmax(mid.x,fmax(mid.y,mid.z)));
    base*=1.f-.384f*far*dim;
    float3 excess=fmax(raw.xyz-envelope,0.f);
    float3 lone=smoothstep(base,base*2.79f,excess);
    // Leave flares in a patch of luminous bokeh in the original
    // exposure. Use the brightest local channel for this decision.
    roll*=1.f-smoothstep(.072f,.246f,fmax(mid.x,fmax(mid.y,mid.z)));
    raw.xyz=mix(raw.xyz,mid,roll*lone);
    @dst.set(raw);
}
