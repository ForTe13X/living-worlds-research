// SPDX-License-Identifier: MIT
// Rounded, split tips. Select directions in the triangle's attached
// tangent field and load each brush with the colour at its centre.
inline float2 filbert_axis(float3 premultiplied)
{
    return (float2)(2.f*premultiplied.x-premultiplied.z,
                    premultiplied.z-2.f*premultiplied.y);
}

@KERNEL
{
    float4 c=@src;
    float3 layer=@lay;
    // A narrow bounce from the neck softens the bottom of the chin.
    // The tangent pass covers the face. Plain skin beneath it receives
    // bounced light, while dark hair, cloth and facial accents reject it.
    float3 response=@medium;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 here=convert_float2(@ixy)+.5f;
    float2 lim=convert_float2(@src.res)-1.51f;
    if(response.x>.72f && response.y<.062f){
        float2 tap=(float2)(0.f,1.669f*scale);
        float2 up=brush_tap(clamp(here+tap,1.51f,lim));
        float2 down=brush_tap(clamp(here-tap,1.51f,lim));
        float top=@lay.bufferSample(up).z;
        float lower=@lay.bufferSample(brush_tap(clamp(here-3.13f*tap,1.51f,lim))).z;
        float upper=@lay.bufferSample(brush_tap(clamp(here+1.91f*tap,1.51f,lim))).z;
        float neck=@lay.bufferSample(down).z;
        float3 front=@src.bufferSample(up).xyz;
        float3 rear=@src.bufferSample(down).xyz;
        float rimdepth=smoothstep(.012f,.086f,front.y-rear.y);
        float cushion=smoothstep(.11f,.97f,top)*(1.f-smoothstep(.05f,.84f,neck));
        float receiver=(1.f-smoothstep(.12f,.64f,lower))*smoothstep(.76f,.99f,upper);
        float3 tissue=@medium.bufferSample(brush_tap(clamp(here-2.083f*tap,1.51f,lim)));
        receiver*=smoothstep(.873f,.999f,tissue.x)*(1.f-smoothstep(.012f,.158f,tissue.y));
        // The neck is an uninterrupted second surface. Reject holes
        // smaller than a strip of skin (gaps between strokes or brows).
        float2 far=brush_tap(clamp(here-4.9f*tap,1.51f,lim));
        float3 tissue_far=@medium.bufferSample(far);
        float neck_far=@lay.bufferSample(far).z;
        receiver*=smoothstep(.93f,.994f,tissue_far.x-tissue_far.y-neck_far);
        float scattered=(.52f+1.03f*(1.f-layer.z)) * rimdepth*cushion*receiver;
        c.xyz+=scattered*(float3)(.041f,.032f,.022f);
    }
    if(layer.z<.045f){ @dst.set(c); return; }
    float2 p=here/scale;
    float loaded=layer.z*(1.f-.82f*response.y);
    float2 pole=filbert_axis(layer);
    float strength=length(pole);
    float2 target=pole/fmax(strength,.001f);
    float angle=.5f*atan2(pole.y,pole.x);
    float2 t=(float2)(cos(angle),sin(angle));
    float2 n=(float2)(-t.y,t.x);

    // Knock down isolated specks of dry pigment, while preserving the
    // two sides of a strong contour and the lights on the upper lids.
    float3 lake=(float3)(0.f);
    float total=1.79f;
    for(int i=-2;i<=2;i++)
    for(int j=-1;j<=1;j++){
        if(i==0 && j==0)continue;
        float2 v=scale*(.774f*(float)i*t+.682f*(float)j*n);
        float3 offset=@src.bufferSample(brush_tap(clamp(here+v,1.51f,lim))).xyz-c.xyz;
        float w=1.f/(1.f+.18f*dot(v,v)/(scale*scale)+21.f*dot(offset,offset));
        total+=w;
        lake+=w*offset;
    }
    // Load a little of the local underpainting back into the tip.
    // Short, low-contrast detail fuses without blunting the lid margin.
    float fill=smoothstep(.044f,.471f,strength);
    float3 base=c.xyz+(.254f+(.238f-.119f*fill)*(1.f-response.y))*loaded*lake/total;
    float value=luminance_of(base);
    float sun=smoothstep(.196f,.596f,value);
    float amount=0.f;
    float3 dabs=(float3)(0.f);
    float2 tile=p/3.67f;
    int2 cell=convert_int2(floor(tile));
    for(int i=-3;i<=3;i++)
    for(int j=-3;j<=3;j++){
        int2 id=cell+(int2)(i,j);
        float2 seed=(float2)(pigment_hash(id,1772),pigment_hash(id,74));
        float2 center=convert_float2(id)+seed;
        float2 delta=(tile-center)*3.67f;
        if(dot(delta,delta)>111.f) continue;
        float2 xy=clamp(center*(3.67f*scale),1.51f,lim);
        float3 touch=@lay.bufferSample(brush_tap(xy));
        if(touch.z<.51f)continue;
        float2 a=filbert_axis(touch);
        float crisp=smoothstep(.08f,.57f,length(a));
        float phi=.5f*atan2(a.y,a.x)+(.678f-.432f*crisp)*(seed.x-.5f);
        // A less certain patch can take shorter cross-strokes.
        phi+=1.86f*(1.f-crisp)*(pigment_hash(id,872)-.5f);
        float2 u=(float2)(cos(phi),sin(phi));
        float2 v=(float2)(-u.y,u.x);
        float along=dot(delta,u);
        float x=along/((2.68f+4.63f*seed.y)*(.79f+.21f*crisp));
        if(fabs(x)>1.f)continue;
        float y=dot(delta,v)+.016f*along*along*(seed.x-.5f);
        float thick=.976f+1.24f*pigment_hash(id,127);
        float tooth=y/thick;
        float fine=grain((float2)(.132f*along,1.085f*y)+seed*81.f);
        float cap=1.f-x*x-tooth*tooth+.318f*fine;
        if(cap<-.3f)continue;
        float dry=pigment_hash(id,17);
        float weight=smoothstep(-.3f,.232f,cap)*(.23f+.77f*dry);
        float agreement=dot(a,target);
        weight*=1.f-.76f*smoothstep(.142f,.574f,strength)*smoothstep(.03f,.58f,-agreement);
        float3 diff=@src.bufferSample(brush_tap(xy)).xyz-base;
        // A raised lip catches the raking light. The root of the
        // opposite edge and furrows between the hairs fall into shadow.
        float bevel=exp(-19.f*(cap-.198f)*(cap-.198f));
        float gather=pigment_hash(id,821)-.5f;
        float3 direction=(float3)(1.f,.941f,.812f);
        float ledge=dot(v,(float2)(-.758f,.653f))*tooth*bevel;
        float bright=smoothstep(.62f,.988f,dry);
        float shape=.06f*gather+.051f*fine+.167f*ledge;
        shape+=.068f*bright*(fine+.936f*ledge+.208f)-.00272f;
        float3 tone=direction*shape*(.483f+.71f*sun);
        tone+=gather*(float3)(.014f,-.008f,-.021f);
        weight*=1.f/(1.f+28.f*dot(diff,diff));
        dabs+=weight*(tone+.57f*diff);
        amount+=weight;
    }
    float3 result=base+.473f*loaded*dabs/fmax(1.f,.82f*amount);
    @dst.set((float4)(clamp(result,0.f,1.f),c.w));
}
