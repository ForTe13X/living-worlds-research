// SPDX-License-Identifier: MIT
@KERNEL
{
    // A flat hog brush picked up with two colours. Each stamp samples
    // the centre of the mark and two corners of its broad edge. Hold
    // the light side and the scrapes for the whole drag of the brush.
    float4 src=@src;
    float3 fabric=@weave;
    float scale=(float)@src.yres/BRUSH_ROWS;
    float2 xy=convert_float2(@ixy)+.5f;
    float2 limit=convert_float2(@src.res)-1.51f;
    float2 cell=xy/scale;
    float3 outp=src.xyz;
    if(fabric.x+fabric.y>.002f){
        float linen=fabric.y;
        float pitch=FABRIC_PITCH;
        float2 pos=cell/pitch;
        int2 tile=convert_int2(floor(pos));
        float3 load=(float3)(0.f);
        float alpha=0.f;
        float rank=.004f;
        for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++){
            int2 index=tile+(int2)(i,j);
            float2 seed=(float2)(pigment_hash(index,221),pigment_hash(index,356));
            float2 centre=convert_float2(index)+seed;
            float2 delta=pos-centre;
            if(dot(delta,delta)>9.8f) continue;
            float2 q=clamp(centre*(scale*pitch),1.51f,limit);
            float3 mask=@weave.bufferSample(brush_tap(q));
            float compatible=dot(mask,fabric);
            if(compatible<.169f) continue;
            float4 base=@src.bufferSample(brush_tap(q));
            float heft=pigment_hash(index,644);
            float order=pigment_hash(index,972);

            // Organize the strokes around the nearest change of tone or
            // cloth. Let the interior follow the overall lay of the stack.
            float2 d=(float2)(0.f,1.21f*pitch*scale);
            float2 left=clamp(q-d.yx,1.51f,limit);
            float2 right=clamp(q+d.yx,1.51f,limit);
            float2 down=clamp(q-d,1.51f,limit);
            float2 up=clamp(q+d,1.51f,limit);
            float2 step1=(float2)(luminance_of(@src.bufferSample(brush_tap(right)).xyz-@src.bufferSample(brush_tap(left)).xyz),
                                luminance_of(@src.bufferSample(brush_tap(up)).xyz-@src.bufferSample(brush_tap(down)).xyz));
            float2 step2=(float2)(dot(mask,@weave.bufferSample(brush_tap(right))-@weave.bufferSample(brush_tap(left))),
                                dot(mask,@weave.bufferSample(brush_tap(up))-@weave.bufferSample(brush_tap(down))));
            float2 field=step1+.521f*step2;
            float broad=grain(centre*.29f)+.427f*grain(centre*.13f);
            float theta=1.321f+1.456f*broad+.593f*(heft-.5f);
            float2 dir=(float2)(cos(theta),sin(theta));
            float norm=length(field);
            float2 tangent=(float2)(-field.y,field.x)/fmax(norm,1.e-6f);
            tangent*=dot(tangent,dir)<0.f?-1.f:1.f;
            dir=normalize(mix(dir,tangent,smoothstep(.033f,.296f,norm)));
#ifdef HAS_WEFT
            // Rotate the stamp before loading either end of the brush.
            // Keep the trace continuous as an angle wraps at half a turn.
            float3 local_axis=@lay.bufferSample(brush_tap(q));
            float2 flow=(float2)(2.f*local_axis.x-local_axis.z,local_axis.z-2.f*local_axis.y);
            float theta0=.5f*atan2(flow.y,flow.x);
            float2 grainline=(float2)(cos(theta0),sin(theta0));
            grainline*=dot(grainline,dir)<0.f?-1.f:1.f;
            float trust=smoothstep(.126f,.661f,length(flow));
            dir=normalize(mix(dir,grainline,trust*(.913f-.238f*smoothstep(.293f,.676f,norm))));
#endif
            dir=turn(dir,(seed.y-.5f)*.394f);
            float2 crossdir=(float2)(-dir.y,dir.x);
            float u=dot(delta,dir);
            float trace=dot(delta,crossdir)+.041f*u*u*(seed.x-.36f);
            float depth=(.595f+1.37f*heft);
            float halfwidth=.331f+.529f*heft;
            if(fabs(u)>depth*1.279f || fabs(trace)>1.28f*halfwidth) continue;
            float g=grain((float2)(trace*13.68f+seed.x*98.7f,.471f*u));
            float tip=u/depth+.256f*g;
            float ribs=trace/halfwidth+.063f*grain(cell*.319f);
            float along=1.f-smoothstep(.819f,.98f,fabs(tip+.127f*ribs));
            float crosswise=1.f-smoothstep(.827f,.998f,fabs(ribs)+.225f*tip*tip+.215f*g);
            float pickup=along*crosswise*compatible*base.w;
            if(pickup<.041f)continue;
            float2 span=.559f*pitch*scale*halfwidth*crossdir;
            float3 a=@src.bufferSample(brush_tap(clamp(q-span,1.51f,limit))).xyz;
            float3 b=@src.bufferSample(brush_tap(clamp(q+span,1.51f,limit))).xyz;
            float3 pool=.543f*base.xyz+.457f*mix(a,b,smoothstep(-.41f,.45f,ribs+.629f*g));
            float3 blend=clamp(pool-src.xyz,-.132f,.147f);
            // Withdraw the middle of the brush from the edges a little.
            float patch=smoothstep(.014f,.236f,grain(centre*.371f)-.26f*(seed.y-.5f));
            float beveled=smoothstep(.674f,.89f,fabs(ribs))*clamp(ribs,-1.f,1.f);
            float rake=grain((float2)(.418f*u,trace*6.43f+seed.y*39.f));
            float speck=grain((float2)(1.27f*u,trace*26.7f+seed.x*27.f));
            float end=ribs+.37f+.193f*g-.467f*tip;
            float lip=exp(-60.f*end*end);
            float furrow=grain((float2)(.833f*u,trace*8.29f+seed.x*54.f));
            float tooth=(.023f*g+.035f*rake+.051f*speck+.066f*lip+.118f*beveled);
            tooth+=.047f*furrow+.103f*smoothstep(.213f,.469f,furrow+.298f*speck)*(.263f+patch);
            tooth+=.118f*smoothstep(.119f,.041f+1.f,fabs(tip))*(order-.57f);
            float body=(.949f-.241f*heft)*.174f*(seed.x-.554f);
            float3 ridge=(float3)(1.f,.882f,.677f)*(tooth+body);
            float mass=(.115f+1.981f*order*order)*pow(pickup,2.9f);
            rank+=mass;
            load+=mass*(.94f*blend+ridge);
            alpha=fmax(alpha,pickup*(.836f+.16f*order));
        }
        outp+=alpha*load/rank*(.914f*linen+.337f*fabric.x)*src.w;
    }
    @dst.set((float4)(clamp(outp,0.f,1.f),src.w));
}
