// SPDX-License-Identifier: MIT
// A single finishing pass for the intercut paper and clear takes.
// Operate on the developed prints, never on the actor's textures.
@KERNEL
{
    float3 c=clamp(@src.xyz,0.f,1.f);
    float2 p=convert_float2(@ixy);
    float2 hi=convert_float2(@src.res)-1.f;
    float light=luminance_of(c);
    float mid=4.f*light*(1.f-light);
    float clear=@stock;

    // Separate light scattered across a highlight from the tight
    // edge of a lash or a lock of hair. Two rings are half a step apart.
    float near=0.f, spill=0.f;
    for(int i=0;i<12;++i){
        float a=(float)i*.523598776f;
        float2 dir=(float2)(cos(a),sin(a));
        float inner=luminance_of(@src.bufferSample(clamp(p+1.68f*dir,0.f,hi)).xyz);
        near+=inner;
        float2 delta=turn(dir,.26f);
        for(int r=0;r<3;r++){
            float l=luminance_of(@src.bufferSample(clamp(p+delta*(4.f+5.f*r),0.f,hi)).xyz);
            spill+=smoothstep(.683f,.976f,l)*(.61f-.277f*r);
            delta=turn(delta,.19f);
        }
    }
    near/=12.f;
    spill/=12.f;
    float3 col=c;
    // Cut on a common mid tone. Roll away the yellow in the white
    // cotton and the harder tungsten return from the studio.
    float lift=exp2(.4545f*@trim)-1.f;
    col+=lift*c*(1.f-smoothstep(.54f,1.f,c));
    col+=clear*(.011f*(1.f-smoothstep(.08f,.39f,light))*(float3)(.67f,.83f,1.26f)
                -.019f*smoothstep(.61f,.97f,light)*(float3)(.38f,.83f,.94f));
    float lamp=smoothstep(.48f,.86f,light);
    float rose=smoothstep(.063f,.216f,c.x-c.z);
    col+=clear*mid*(float3)(-.007f,-.001f,.015f)*rose;
    col=mix(col,luminance_of(col),(clear*.065f+.028f)*lamp);
    col+=@bloom*spill*(1.f-smoothstep(.32f,.96f,light))*(float3)(.095f,.042f,.022f);
    col+=(.059f+.248f*clear)*clamp(light-near,-.08f,.08f);

    // Ground stays put, emulsion changes at the shutter. Use mostly
    // correlated luminance grain so freckles and irises keep their colour.
    float2 q=p+1.7f*grain(p*.088f);
    float tooth=.027f*grain(turn(q,.61f)*(float2)(.172f,1.12f))
        +.019f*grain(turn(p,-.42f)*(float2)(.22f,.69f))
        +.016f*grain(p*.252f)+.009f*grain(p*.066f)
        +.026f*(pigment_hash(@ixy,72)-.5f);
    int seed=727*(int)@shutter;
    float silver=(pigment_hash(@ixy,seed)+pigment_hash(@ixy,seed+1493)-1.f)*.016f;
    col+=@grain_gain*(.11f+.89f*mid)*(tooth*clear+silver);
    @dst.set((float4)(mix(c,clamp(col,0.f,1.f),@strength),1.f));
}
