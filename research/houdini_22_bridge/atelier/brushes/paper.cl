// SPDX-License-Identifier: MIT
@KERNEL
{
    float4 beauty = @src;
    float scale = (float)@src.yres / BRUSH_ROWS;
    float2 p = convert_float2(@ixy) / scale;
    float2 uv = p/(float2)(768.f,1024.f);
    p.x+=SHEET_OFFSET;
    // The ground is procedurally laid rag paper, independent of the light rig.
    float tooth = .042f * grain(p*.017f) + .069f*grain(turn(p,-.46f)*(float2)(.26f,.67f))
                + .051f * grain(turn(p,.78f)*(float2)(.11f,.79f)) + .017f*grain(p*.004f);
    float3 paper = (float3)(.693f,.575f,.477f)+tooth;
    paper+=grain(p*.089f)*(float3)(.013f,-.001f,-.017f);

    float2 jitter = (float2)(grain(p*.013f+61.f),grain(p*.018f+17.f));
    float2 flick = turn(p+10.f*jitter,-.73f)*(float2)(.032f,.62f);
    float2 scuff = turn(p+13.f*jitter,.48f)*(float2)(.049f,.36f);
    float2 hatch = turn(p+6.f*jitter,1.31f)*(float2)(.029f,.63f);
    float bristle = .27f*grain(flick)+.47f*grain(p*.032f)+.24f*grain(p*.189f);
    bristle += .26f*grain(scuff)+.13f*grain(hatch)+.18f*grain(p*.59f);
#ifdef FULL_FRAME
    // The live set fills the gate on all four sides.
    float coverage = beauty.w;
#else
    // Break up the silhouette with three widths of loaded,
    // dragged brush. Keep the strokes broad across the chest,
    // steeper on the two shoulders and short at the edges.
    float right=SHEET_OFFSET/768.f;
    float2 face=(float2)(uv.x*768.f-387.f-right*11.f,p.y);
    float dist=fabs(face.x)/369.f;
    float bias=smoothstep(.32f,.91f,dist);
    float rich=1.f-smoothstep(38.f,99.f,fabs(face.x-right*92.f-21.f));
    float2 drift=p+1.86f*jitter;
    float2 pull=turn(drift,-.37f);
    float2 fall=turn(drift+.71f*jitter,-.96f);
    float2 crosshatch=turn(drift+2.74f*jitter,1.128f);
    float strokes=smoothstep(-.18f,.161f,grain(p*.0131f)+.329f*bias);
    float2 flow=mix(pull,fall,step(.59f,strokes));
    flow=mix(flow,crosshatch,step(.789f,rich+grain(p*.0132f)));
    float load=grain(flow*(float2)(.012f,.095f));
    float drag=grain(flow*(float2)(.017f,1.17f));
    float teeth=grain(flow*(float2)(.039f,2.13f));
    float hedge=grain(crosshatch*(float2)(.021f,.66f));
    float rake=grain(pull*(float2)(.017f,1.13f));
    float edge=face.y-(6.f+137.f*pow(dist,2.42f)-14.f*rich);
    float finish=23.f*jitter.x + 12.f*jitter.y + 22.f*bristle;
    finish+=61.f*load+51.f*drag+14.f*teeth+14.f*hedge+19.f*rake;
    finish *= .814f-.28f*rich;
    float shoulder=342.f-fabs(face.x)+53.f*jitter.x+48.f*drag+46.f*bristle;
    // Let the pose carry the stroke up the far shoulder and across
    // the loose edge of the nearer sleeve. Keep the last dark fold
    // of the hanging silk interrupted as the paint runs dry.
    float ease = smoothstep(98.f,283.f,-face.x);
    float fadeout = 1.f-smoothstep(34.f,93.f,face.y);
    edge += 26.f*ease-16.f*fadeout*rich;
    // Let the dry blade end unevenly just before the paper edge.
    float wool=1.f-smoothstep(58.f,128.f,fabs(face.x+174.f-right*52.f));
    edge-=11.7f*wool;
    edge+=right*(15.5f*rich+3.1f)+5.f*ease;
    shoulder += 36.f*ease;
    // At the heel of the brush a few bristles still hold colour while
    // their neighbours chatter on the paper. Short gaps scatter across
    // adjacent hairs of the brush, breaking the long diagonal comb.
    float2 rag=turn(p+4.2f*jitter,.63f);
    float dragout=grain(rag*(float2)(.213f,.438f))
        +.72f*grain(turn(p,-.647f)*(float2)(.31f,.589f))+.414f*grain(p*.871f);
    float clump=grain((drift+5.f*jitter)*.124f)+.41f*grain(drift.yx*.48f);
    float ink=(17.f+12.f*rich)*dragout+(13.f+6.f*rich)*clump;
    float worn=smoothstep(78.f,168.f,-face.x);
    float frayed=1.f-smoothstep(14.f,59.f,face.y);
    float back=1.f-smoothstep(31.f,81.f,fabs(face.x-235.f));
    edge+=3.2f*worn-12.f*right*worn*frayed+11.f*right*back;
    edge+=rich*(7.4f-1.6f*frayed-right*3.72f);
    float pressure=fmin(shoulder+.53f*ink,edge+(.82f-.269f*rich)*finish+ink);
    float wash=1.f-smoothstep(-18.f,18.f,pressure);
    float coverage = beauty.w*(1.f-wash*(1.f-smoothstep(.16f,.314f,uv.y)));
#endif
    float3 pigment = pow(fmax(beauty.xyz/fmax(.001f,beauty.w),(float3)(0.f)),(float3)(1.f/2.2f));
    float value = luminance_of(pigment);
    // A warm glaze in the deepest shadows, and a shoulder for the brightest hair.
    pigment = mix((float3)(value),pigment,.955f);
    pigment = (float3)(.028f,.015f,.006f) + .976f*pigment;
    pigment = fmin(pigment,(float3)(.85f)) + .155f*(1.f-exp(-6.5f*fmax(pigment-.85f,(float3)(0.f))));
    float3 color = mix(paper,pigment,clamp(coverage,0.f,1.f));
    @dst.set((float4)(color,coverage));
}
