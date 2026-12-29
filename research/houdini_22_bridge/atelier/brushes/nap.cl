// SPDX-License-Identifier: MIT
// Bias of the pattern pieces at the current shoulder and neck angles.
// The director on paper has its y component reflected from USD's image.
inline float2 weft_pole(float3 f)
{
    return (float2)(2.f*f.x-f.z,f.z-2.f*f.y);
}

@KERNEL
{
    float4 src=@src;
    float3 field=@lay;
    float2 axis=weft_pole(field);
    float norm=length(axis);
    if(norm<.071f || field.z<.128f){
        @dst.set(src);
        return;
    }
    float neck=@medium.x;
    float felt=@medium.y;
    float linen=@weave.y;
    float tweed=@weave.x;
    float confidence=smoothstep(.082f,.686f,norm)*field.z;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 limit=convert_float2(@src.res)-1.51f;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 p=xy/scale;
    float a=.5f*atan2(axis.y,axis.x);
    float2 t=(float2)(cos(a),sin(a));
    // Lift pigment along the direction of the nap. The first moment
    // of an isolated line must remain fixed. Always take paired taps.
    float3 pickup=(float3)(0.f);
    float sum=1.387f;
    for(int i=-5;i<=5;i++){
        if(i==0)continue;
        float k=convert_float(i);
        float2 q=clamp(xy+t*scale*(.491f+.146f*fabs(k))*k,1.51f,limit);
        float3 diff=@src.bufferSample(brush_tap(q)).xyz-src.xyz;
        float2 test=weft_pole(@lay.bufferSample(brush_tap(q)));
        float affinity=dot(test,axis)/fmax(length(test)*norm,.002f);
        float wt=(.571f+.429f*affinity)/(1.f+.039f*k*k+32.f*dot(diff,diff));
        sum+=wt;
        pickup+=wt*diff;
    }
    float3 paint=src.xyz+confidence*pickup/sum*(.612f*neck+.477f*linen+.61f*felt+.422f*tweed);
    // A loaded flat pulls two uneven bristles along the cut. Hairs
    // split at the release and a dry lip catches the light at one edge.
    float2 tile=p/6.74f;
    int2 base=convert_int2(floor(tile));
    float relief=0.f;
    float mass=.318f;
    for(int i=-2;i<=2;i++)
    for(int j=-2;j<=2;j++){
        int2 key=base+(int2)(i,j);
        float2 jitter=(float2)(pigment_hash(key,61),pigment_hash(key,1405));
        float2 center=convert_float2(key)+jitter;
        float2 r=tile-center;
        if(dot(r,r)>5.53f)continue;
        float2 q=clamp(center*(6.74f*scale),1.51f,limit);
        float2 pole=weft_pole(@lay.bufferSample(brush_tap(q)));
        float support=dot(pole,axis)/norm;
        if(support<.173f)continue;
        float theta=.5f*atan2(pole.y,pole.x)+.21f*(jitter.y-.5f);
        float2 d=(float2)(cos(theta),sin(theta));
        float u=dot(r,d);
        float w=dot(r,(float2)(-d.y,d.x))+.058f*u*u*(jitter.x-.5f);
        float width=.237f+.426f*jitter.y;
        float v=w/width;
        float dry=pigment_hash(key,2138);
        float along=u/(.876f+1.338f*dry);
        if(fabs(v)>1.274f || fabs(along)>1.2f)continue;
        float grit=grain((float2)(u*.831f,v*5.39f+jitter.y*831.f));
        float ends=1.f-smoothstep(.541f,1.096f,fabs(along)+.329f*grit+.109f*v*v);
        float body=ends*(1.f-smoothstep(.489f,1.18f,fabs(v)));
        float depth=(.512f+1.42f*dry)*smoothstep(.109f,.571f,support);
        float ridge=v+.732f+.136f*grit-.068f*along;
        float bevel=ends*(exp(-118.f*ridge*ridge)-.568f*exp(-48.f*(ridge+.217f)*(ridge+.217f)));
        float strip=grain((float2)(u*.266f+jitter.y*13.f,v*2.66f+17.f*jitter.x));
        float bias=(jitter.x-.5f)*.723f +.381f*grit+.269f*strip;
        relief+=depth*(body*bias+.461f*bevel);
        mass+=depth*body;
    }
    float amount=.108f*neck+.143f*linen+.095f*felt+.12f*tweed;
    float wet=.657f+.343f*smoothstep(.17f,.61f,src.y);
    paint+=wet*amount*confidence*(float3)(1.f,.933f,.836f)*relief/fmax(1.f,sqrt(mass));
    @dst.set((float4)(clamp(paint,0.f,1.f),src.w));
}
