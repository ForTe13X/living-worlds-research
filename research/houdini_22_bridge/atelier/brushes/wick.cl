// SPDX-License-Identifier: MIT
// Carry a broken trail of wax across the planes of the face. Construct
// two crossing strokes, using the same edge for their light and shade.
// All spacings are in paper coordinates so larger prints add fine detail
// instead of adding finer white noise.
inline float drag_pigment(float2 p, float phase)
{
    float2 grainline=turn(p,phase);
    float2 jitter=grainline*.119f;
    grainline.y += .63f*grain(jitter)+.16f*grain(jitter*3.7f);
    float2 tooth=grainline*(float2)(.25f,.924f);
    float ridge=grain(tooth);
    float hollow=grain(tooth+(float2)(.04f,.974f));
    float fibre=grain(tooth*(float2)(1.8f,1.73f)+20.74f);
    float draw=grain(grainline*(float2)(.091f,.16f));
    float edge=.171f*smoothstep(.26f,.49f,ridge+.317f*fibre);
    return (.342f+.954f*smoothstep(-.41f,.311f,draw))*(.679f*ridge-.311f*hollow+.29f*fibre+edge-.019f);
}

@KERNEL
{
    // Brush dry paint along coherent ridges. A structure tensor finds
    // the local direction even when adjacent strands have opposite edges.
    float4 src=@src;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 lim=convert_float2(@src.res)-1.51f;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 p=xy/scale;
    float2 dx=(float2)(.97f*scale,0.f);
    float3 energy=(float3)(0.f);
    for(int j=-1;j<=1;j++)
    for(int i=-1;i<=1;i++){
        float2 q=xy+2.02f*scale*(float2)(i,j);
        float3 gx=@src.bufferSample(brush_tap(clamp(q+dx,1.51f,lim))).xyz-@src.bufferSample(brush_tap(clamp(q-dx,1.51f,lim))).xyz;
        float3 gy=@src.bufferSample(brush_tap(clamp(q+dx.yx,1.51f,lim))).xyz-@src.bufferSample(brush_tap(clamp(q-dx.yx,1.51f,lim))).xyz;
        float h=luminance_of(gx),v=luminance_of(gy);
        energy+=(float3)(h*h-v*v,2.f*h*v,h*h+v*v);
    }
    float power=length(energy.xy);
    float coherence=power/(energy.z+.0026f);
    float theta=.5f*atan2(energy.y,energy.x+1.e-12f);
    float2 n=(float2)(cos(theta),sin(theta));
    float2 t=(float2)(-n.y,n.x);
    // Sum brush fibres from both directions so an axis reversal leaves
    // no discontinuity. Lift each broken edge on its sun-facing side.
    float drag=0.f;
    float shadow=0.f;
    for(int k=-7;k<=7;++k){
        float2 q=p+t*((float)k*.57f);
        float w=1.f-.11f*fabs((float)k);
        drag+=w*grain(1.37f*q);
        shadow+=w*grain(1.37f*(q+(float2)(.493f,-.596f)));
    }
    float val=luminance_of(src.xyz);
    float mass=smoothstep(.01f,.122f,power)*smoothstep(.35f,.81f,coherence);
    float3 l=@src.bufferSample(brush_tap(clamp(xy+2.16f*scale*n,1.51f,lim))).xyz;
    float3 r=@src.bufferSample(brush_tap(clamp(xy-2.16f*scale*n,1.51f,lim))).xyz;
    float3 crest=src.xyz-.5f*(l+r);
    float ink=grain(.127f*p);
    float loaded=smoothstep(-.31f,.34f,ink+.32f*drag);
    float accent=(.11f*drag-.063f*shadow)*(.53f+.47f*loaded);
    float rich=1.f-smoothstep(.241f,.493f,val);
    float ochre=smoothstep(.18f,.276f,src.y-src.z);
#ifdef FULL_FRAME
    float cap=(1.f-(.31f*(@weave).x+.19f*(@weave).y));
#else
    float cap=(smoothstep(215.f,410.f,p.y));
#endif
    float weight=mass*(.29f+.447f*rich+1.01f*ochre)*cap;
    float3 wax=clamp(crest,-.101f,.106f)*(.048f+.36f*ink);
    float3 gold=(float3)(1.f,.88f,.68f);
    float3 after=src.xyz+weight*(accent*gold+wax)*src.w;
    // Flecks of raw umber break through the laid colour, especially on
    // the rough, nearly neutral felt and at the ends of loaded strokes.
    float dark=1.f-smoothstep(.214f,.393f,val);
    float felt=dark*(1.f-smoothstep(.031f,.098f,src.x-src.y));
    float embossed=.117f+.123f*dark+.333f*felt+.29f*ochre;
    float dust=grain((p+.79f*grain(p*.42f))*1.056f);
    float wisps=grain(turn(p+.76f*grain(.51f*p),.638f)*(float2)(.431f,1.504f));
    float grit=grain(turn(p+.6f*grain(.185f*p),.24f)*(float2)(1.2f,.993f));
    float lift=(.47f*dust+.56f*grit+.281f*wisps);
    float speckles=smoothstep(.315f,.49f,dust+.48f*wisps);
    float dragmark=grain(turn(p+.76f*grain(.27f*p),.738f)*(float2)(.17f,1.344f));
    float blade=smoothstep(.281f,.49f,dragmark+.45f*lift);
    float rise=.162f*lift+.12f*(speckles-.091f)+.107f*(blade-.115f);
    float ivory=smoothstep(.54f,.83f,src.x)*smoothstep(.201f,.305f,src.y-src.z);
#ifdef FULL_FRAME
    // A dab on deep felt can exceed the light actually reaching the brim.
    // Let the tooth open up along lit ridges and compress it in shadow.
    embossed*=.294f+.404f*smoothstep(.087f,.534f,val)+.126f*mass;
#endif
    after+=cap*src.w*(embossed*rise*gold+ivory*(float3)(.009f,-.024f,.029f));
    float3 material=@medium;
    float bare=1.f-fmax(fmax(material.x,material.y),material.z);
    float wool=bare*smoothstep(.14f,.76f,src.w);
    after=mix(after,src.xyz,.972f*wool);
    after=mix(after,src.xyz,material.x*(.667f+.223f*material.y));
    // Brush each plane along its tangent. Blend four stationary stroke
    // directions, using the same weight in either direction on the axis.
    // Rotating the coordinate system per pixel would break the strokes.
    float2 rag=p+1.06f*(float2)(grain(p*.157f), grain(p.yx*.128f));
    float phi=4.32f*grain(p*.0181f)+2.41f*grain(p.yx*.033f);
    float2 drydir=(float2)(cos(phi),sin(phi));
    float follow=.91f*smoothstep(.1f,.842f,coherence);
    float streak=0.f;
    float norm=0.f;
    for(int k=0;k<4;k++){
        float angle= .144f + .78539816f * (float)k;
        float2 axis=(float2)(cos(angle),-sin(angle));
        float a=dot(t,axis), b=dot(drydir,axis);
        float wt=mix(b*b,a*a,follow);
        wt=.032f+wt*wt*wt;
        streak+=wt*drag_pigment(rag+((float)k*46.6f),angle);
        norm+=wt*wt;
    }
    streak*=rsqrt(norm);
    float warm=grain(turn(rag+34.36f,-.782f)*(float2)(1.173f,1.046f));
    float counter=grain(turn(rag*.928f,.416f)+93.269f);
    float relief=.056f*streak+.046f*warm+.036f*counter;
    float threshold=smoothstep(.227f,.457f,streak+.557f*counter);
    relief+=(threshold-.123f)*.021f;
    float damp=material.x*(1.f-.736f*material.y)*(.542f+.487f*smoothstep(.079f,.421f,src.y));
    after+=damp*relief*(float3)(1.f,.973f,.879f);
    // Looser, longer strokes follow the linen. Save the broken
    // ochre specks for the darker herringbone.
    float stroke=.05f*streak + .034f*(threshold-.111f);
    float nub=.117f*(speckles-.07f)+.131f*(blade-.119f);
    float variety=smoothstep(.061f,.142f,src.x-src.y);
    float velvet=smoothstep(.022f,.067f,src.x-src.y);
    float3 bounce=(float3)(.038f,.021f,.007f)*smoothstep(.102f,.191f,val);
    float3 textile=@weave;
    float3 yarn=mix(.739f*nub*(float3)(1.f,.756f,.47f),stroke*gold,variety);
#ifdef FULL_FRAME
    // Bare pixels also include the street, the window and the bokeh.
    // Restrict the bright broken yarn to measured wardrobe coverage.
    wool*=clamp(1.25f*textile.x+.43f*textile.y,0.f,1.f);
#endif
    after+=wool*(.887f*velvet*yarn+bounce*(1.f-.731f*variety));
    after=mix(after,src.xyz,.879f*textile.z+.459f*textile.y+.483f*textile.x);
    @dst.set((float4)(clamp(after,0.f,1.f),src.w));
}
