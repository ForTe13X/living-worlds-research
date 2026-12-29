// SPDX-License-Identifier: MIT
@KERNEL
{
    // Work in the palette of the print. A soft glaze gathers colour across
    // quiet cheek planes without bleeding from the lashes into the sclera.
    float4 sample=@src;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 p=xy/scale;
    float2 lim=convert_float2(@src.res)-1.51f;
    float3 c=sample.xyz;
    float light=luminance_of(c);
    float face=sample.w*smoothstep(.078f,.21f,c.x-c.y)*smoothstep(.174f,.34f,light)
               *(1.f-smoothstep(.216f,.285f,c.y-c.z));
#ifdef FULL_FRAME
    float cloth=(.31f*(@weave).x+.19f*(@weave).y)*sample.w;
#else
    float cloth=(1.f-smoothstep(202.f,391.f,p.y))*sample.w;
#endif
    float3 sum=(float3)(0.f);
    float weight=0.f;
    float2 ray=(float2)(.813f,.582f);
    float2 turnby=(float2)(-.73737f,.67549f);
    for(int k=0;k<58;k++){
        float r=.53f+2.89f*sqrt(k+.3f);
        float2 step=ray*r;
        float4 n=@src.bufferSample(brush_tap(clamp(xy+step*scale,1.51f,lim)));
        float3 delta=n.xyz-c;
        float w=n.w*exp(-9.63f*dot(delta,delta)-.00168f*r*r);
        weight+=w;
        sum+=n.xyz*w;
        ray=(float2)(dot(ray,(float2)(turnby.x,-turnby.y)),dot(ray,turnby.yx));
    }
    float3 mean=(c+sum)/(1.f+weight);
    float conf=smoothstep(8.f,38.f,weight);
    float3 pigment=mix(c,mean,(.052f+.215f*conf)*face+.108f*cloth);
    // A little vermilion in the halftones and a cool reflected value.
    float mids=face*smoothstep(.33f,.56f,light)*(1.f-smoothstep(.593f,.76f,light));
    pigment+=mids*(float3)(.009f,.007f,.006f);
    pigment-=face*smoothstep(.556f,.71f,light)*(float3)(.035f,.022f,.010f);
    float3 m=@medium;
    pigment=mix(pigment,c,.58f*m.x*m.y);
    @dst.set((float4)(pigment,sample.w));
}
