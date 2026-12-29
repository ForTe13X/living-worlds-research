// Moderate shoulder and chroma compression in the brightest golds.
#bind layer glow float4
#bind parm diffusion float
#bind parm gain float
#bind parm seed int
#bind parm acutance float
#bind parm contrast float

inline float3 response(float3 x)
{
    float3 film = x*(1.95f*x+.119f)/(x*(1.89f*x+.644f)+.203f);
    return pow(fmax(film,0.f),(float3)(1.f/2.33f));
}

@KERNEL
{
    float2 p = (convert_float2(@ixy)+.5f)/convert_float2(@src.res)-.5f;
    float3 c = fmax(@src.xyz,0.f);
    float3 bloom = fmax(0.f,@glow.xyz);
    c += @diffusion * (float3)(1.041f,.709f,.518f)*bloom;
    // Sample at a fraction of the film height. Clip the contribution
    // of bright outliers so an edge cannot print a dark halo into sky.
    if (@acutance > 0.f){
        // bufferSample starts at the centre of texel zero. Vignette p is normalised.
        float2 loc = convert_float2(@ixy);
        float2 bounds = convert_float2(@src.res)-2.f;
        float radius = 1.29f*(float)@src.yres/1080.f;
        float3 laplace = 0.f;
        float3 cap = .019f+.512f*fmax(@src.xyz,0.f);
        for(int i=0;i<8;i++){
            float2 axis=(float2)(cos(.785398f*i),sin(.785398f*i));
            float2 q = clamp(loc+axis*radius,1.f,bounds);
            float3 neighbour = fmax(@src.bufferSample(q).xyz,0.f);
            laplace += clamp(@src.xyz-neighbour,-cap,cap);
        }
        float a = .125f*clamp(@acutance,0.f,1.f);
        c = fmax(0.f,c+a*laplace*(1.f-smoothstep(.41f,2.12f,luminance_of(c))));
    }
    float l = luminance_of(c);
    float2 xy = p*(float2)(.94f,1.18f);
    float density = exp(-1.37f*dot(xy,xy));
    c *= @gain*density*(float3)(1.008f,.985f,1.03f);
    float3 dye = mix((float3)(l), c, .94f);
    float3 col = response(dye);
    col = mix(col,response((float3)(l*density*@gain)),.197f*smoothstep(.63f,6.27f,l));
    float printer = clamp(@contrast,-1.f,1.6f);
    col = (col-.38f)*(1.087f+.042f*printer)+(.371f-.007f*printer);
    float exposure = luminance_of(col);
    float toe = 1.f-smoothstep(.097f,.56f,exposure);
    col += (float3)(.023f,.031f-.002f*printer,.037f-.001f*printer)*toe;
    float grain = pigment_hash(@ixy,@seed*101+46) + pigment_hash(@ixy,@seed*53+239)-1.f;
    col += (.0146f-.0082f*toe)*grain;
    @dst.set((float4)(clamp(col,0.f,1.f),1.f));
}
