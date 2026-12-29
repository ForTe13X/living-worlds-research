// SPDX-License-Identifier: MIT
@KERNEL
{
    // Directional diffusion through a thin film of oil. Work in original
    // paper units, preserving the scale of the brush at different resolutions.
    float4 src=@src;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 lim=convert_float2(@src.res)-1.51f;
    float2 pos=xy/scale;
    float2 drag=.39f*(float2)(grain(pos*.791f),grain(.621f*pos.yx+34.91f));
    float3 material=@medium;
    float skin=material.x;
    float detail=material.y*skin;
    float3 thin=(2.37f-.516f*skin)*src.xyz;
    float3 halo=(float3)(0.f);
    float2 r=(float2)(1.f,0.f);
    for(int k=0; k<8; ++k){
        thin+=@src.bufferSample(brush_tap(clamp(xy+(drag+(.611f+.196f*skin)*r)*scale,1.51f,lim))).xyz;
        halo+=@src.bufferSample(brush_tap(clamp(xy+2.53f*r*scale,1.51f,lim))).xyz;
        r=.70710678f*(float2)(r.x-r.y,r.x+r.y);
    }
    thin/=(10.37f-.516f*skin);
    halo*=.125f;
    float3 h=thin-halo;
    float ink=smoothstep(.06f,.247f,length(src.xyz-halo));
    float clear=smoothstep(.147f,.462f,luminance_of(src.xyz)-luminance_of(thin));
#ifdef FULL_FRAME
    float wet=(.31f+.309f*ink)*(1.f-.93f*clear)*src.w*(1.f-(.31f*(@weave).x+.19f*(@weave).y));
#else
    float wet=(.31f+.309f*ink)*(1.f-.93f*clear)*src.w*(smoothstep(210.f,385.f,pos.y));
#endif
    float3 c=mix(src.xyz,thin+.041f*h,wet);
    // Diffuse the underlying brushwork in a film of oil, keeping
    // the high glints discontinuous and the individual hairs dry.
    float3 oil=.879f*thin+.121f*halo;
    float v=luminance_of(src.xyz)-luminance_of(.54f*halo+.46f*oil);
    float clearcoat=smoothstep(.079f,.201f,v);
    float wash=skin*(.486f-.276f*detail)*(1.f-.951f*clearcoat);
    float bare=1.f-fmax(fmax(material.x,material.y),material.z);
    float wool=bare*smoothstep(.07f,.65f,src.w);
    c=mix(c,oil,wash);
    c=mix(c,.587f*thin+.413f*halo,wool*(.413f+.382f*smoothstep(.029f,.091f,src.x-src.y))*(1.f-.831f*clearcoat));
    c=mix(c,src.xyz,(.933f+.059f*clearcoat)*detail);
    // The raised nap of tweed accepts a pooled glaze. Silk is thin
    // enough for the resist dots to cut through to the first layer.
    float3 fabric=@weave;
    c=mix(c,src.xyz,.926f*fabric.z+.554f*fabric.y+.223f*fabric.x);
    // Diffusion in thin, translucent layers of lake pigment. Resolve
    // the edge of the shining window while losing the hard lash roots.
    float lake = smoothstep(.312f,.943f,detail);
    float veil = (.614f-.513f*clearcoat)*lake;
    c=mix(c,.823f*thin+.177f*halo,veil);
    @dst.set((float4)(c,src.w));
}
