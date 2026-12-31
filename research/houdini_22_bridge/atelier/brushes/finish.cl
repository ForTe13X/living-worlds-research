// SPDX-License-Identifier: MIT
@KERNEL
{
    float4 sample = @src;
    float scale = (float)@src.yres / BRUSH_ROWS;
    float2 xy = convert_float2(@ixy)+.5f;
    float2 p = xy/scale;
    p.x+=SHEET_OFFSET;
    float inverse = 1.f - sample.w;
    float h = grain(p*.034f);
    float2 dx = (float2)(1.53f*scale,0.f);
    float2 dy = dx.yx;
    float3 high = sample.xyz-.25f*(@src.bufferSample(brush_tap(clamp(xy+dx,1.51f,convert_float2(@src.res)-1.51f))).xyz+
            @src.bufferSample(brush_tap(clamp(xy-dx,1.51f,convert_float2(@src.res)-1.51f))).xyz+@src.bufferSample(brush_tap(clamp(xy-dy,1.51f,convert_float2(@src.res)-1.51f))).xyz+@src.bufferSample(brush_tap(clamp(xy+dy,1.51f,convert_float2(@src.res)-1.51f))).xyz);
    float3 wide = sample.xyz-.25f*(@src.bufferSample(brush_tap(clamp(xy+dx*3.45f,1.51f,convert_float2(@src.res)-1.51f))).xyz+
            @src.bufferSample(brush_tap(clamp(xy-dx*3.45f,1.51f,convert_float2(@src.res)-1.51f))).xyz+@src.bufferSample(brush_tap(clamp(xy-dy*3.45f,1.51f,convert_float2(@src.res)-1.51f))).xyz+@src.bufferSample(brush_tap(clamp(xy+dy*3.45f,1.51f,convert_float2(@src.res)-1.51f))).xyz);
    float tooth = .016f*(pigment_hash(@ixy,74)-.5f)
                + .026f*grain(turn(p,.69f)*(float2)(.86f,.48f));
    float2 diagonal = turn(p,.61f);
    float scrape = grain(diagonal*(float2)(.096f,1.06f)+.32f*grain(p*.053f));
    float gouge = (grain(turn(p,-.35f)*(float2)(.22f,.74f))-.025f)*.023f;
    float scrape2 = grain(turn(p,.08f)*(float2)(.19f,.83f)+.27f*grain(p*.09f));
    float pigment = tooth+.016f*scrape+gouge+.019f*scrape2;
    pigment += .015f*grain(p*.235f)+.013f*grain(p*.071f);
    pigment += .037f*(pigment_hash(@ixy,45)-.5f);
    // Preserve visible tooth when the print is measured with a 2 x 2 aperture.
    float fibre=1.f+.28f*smoothstep(1.f,2.f,scale);
    float glaze=smoothstep(.18f,.42f,sample.y)*(1.f-smoothstep(.65f,.77f,sample.y))*sample.w;
    float spatter=grain(turn(p,1.12f)*(float2)(1.34f,.76f));
    // The narrow raised lip of a dry streak has a highlight and a shadow.
    float2 etch=turn(p+1.43f*grain(p*.26f),.742f)*(float2)(.174f,.84f);
    float lip=grain(etch);
    float smear=lip-grain(etch+(float2)(.02f,.81f));
    pigment+=glaze*(.029f*spatter+.018f*smear);
    pigment+=.025f*glaze*(pigment_hash(@ixy,553)-.5f);
    float2 marsh=turn(p+2.21f*grain(p*.11f),.64f)*(float2)(.176f,1.28f);
    pigment+=inverse*(.045f*grain(marsh)+.032f*(pigment_hash(@ixy,3266)-.5f));
#ifdef FULL_FRAME
    float textile=(.31f*(@weave).x+.19f*(@weave).y)*sample.w*textile_tooth(sample);
#else
    float textile=(1.f-smoothstep(151.f,347.f,p.y))*sample.w*textile_tooth(sample);
#endif
    pigment+=textile*(.064f*grain(marsh)+.079f*(pigment_hash(@ixy,3268)-.5f));
    float wool=textile*(1.f-smoothstep(.3f,.48f,sample.y));
    float2 crosshatch=turn(p+.94f*grain(p*.12f),.835f);
    float burl=grain(crosshatch*(float2)(.196f,.71f))+.54f*grain(crosshatch.yx*(float2)(.17f,.92f));
    pigment+=wool*(.084f*burl+.076f*(pigment_hash(@ixy,462)-.5f));
    float3 material=@medium;
    // Vary direction in broad local patches so adjacent marks group
    // like the teeth of a flat brush. The end of the pull takes less
    // paint than its ridge. Keep isolated white dust out of the silk.
    // The exposed paper beneath a frayed hem takes no fabric finish.
    float3 fabric=@weave*smoothstep(.031f,.963f,sample.w);
    float rawcloth=sample.w*(1.f-fmax(fmax(material.x,material.y),material.z));
#ifdef FULL_FRAME
    // In a full shot the floor, set and shoes share a frame with the
    // tweed. Only transfer the palette knife onto the named fabrics.
    rawcloth*=clamp(1.29f*fabric.x+.72f*fabric.y+.33f*fabric.z,0.f,1.f);
#endif
    float lightweave=smoothstep(.254f,.596f,sample.y);
    float weft=smoothstep(.029f,.079f,sample.x-sample.y);
    float twill=smoothstep(.013f,.07f,sample.x-sample.y);
    float2 sheet=p+3.15f*(float2)(grain(p*.026f),grain(p.yx*.024f))+
                     .157f*(float2)(grain(p*.192f),grain(p.yx*.258f));
    float splay=grain(p*.018f)+.21f*grain(p*.046f);
    float sum=0.f;
    float running=smoothstep(-.134f,.051f,splay);
    for(int lane=0;lane<2;lane++){
        float2 pull=turn(sheet,lane==0?-1.092f:.961f);
        float2 chalk=pull*(float2)(.033f,.534f);
        float hilite=grain(chalk);
        float edge=hilite-grain(chalk+(float2)(.042f,.691f));
        float rake=grain(pull*(float2)(.032f,1.312f));
        float broken=grain(pull*(float2)(.087f,.136f));
        float raised=smoothstep(.211f,.491f,edge+.133f*rake);
        float drypaint=smoothstep(.16f,.46f,broken+.62f*hilite);
        float bristleweight=lane==0?running:1.f-running;
        sum+=( (.153f*edge+.069f*rake+.062f*(raised-.197f))*(.884f+.91f*broken) +.077f*(drypaint-.128f))*bristleweight;
    }
    float strokes=sum*rsqrt(running*running+(1.f-running)*(1.f-running));
    float2 lay=turn(sheet,.825f)*(float2)(.329f,.824f);
    float relief=grain(lay)-grain(lay+(float2)(.061f,.681f));
    float stem=smoothstep(.16f,.496f,grain(lay*.923f)+.238f*relief);
    float flecks=.183f*(stem-.175f)+.088f*relief;
    float tone=mix(.893f*flecks*twill,.628f*strokes,lightweave);
    tone=mix(tone,.709f*flecks*(.401f+.287f*twill),fabric.x);
    tone=mix(tone,.129f*strokes,fabric.y);
    pigment=mix(pigment,pigment*(.431f+.115f*weft-.177f*fabric.y)+tone,rawcloth);
    // The collar reflects the sun into the open neck. A shoulder on
    // large white highlights retains the umber in its folded edge.
    float white=.126f*smoothstep(.725f,.956f,sample.y);
    float3 linen=(float3)(.779f,1.f,.735f)*white;
    float3 brown=(float3)(.008f,.024f,.033f)*twill*(1.f-lightweave);
    sample.xyz+=rawcloth*(brown-linen);
    float skin=material.x;
    float accent=skin*material.y;
    float hat=fmax(material.y-skin,0.f);
    float fibre_scale=1.f-.734f*skin-.106f*accent-.636f*hat-.648f*material.z;
#ifdef FULL_FRAME
    // Let the geometry and the light carry the small details in motion.
    fibre_scale*=.512f+.262f*rawcloth;
#endif
    float3 raw = sample.xyz+fibre_scale*fibre*pigment*tooth_gain(sample)*(.997f-.268f*glaze+.379f*textile);
    // Fibres catch the tip of a fine brush. One scale of tooth stays
    // fixed on the sheet as the image resolution increases.
    float2 dabs=turn(p,.423f)+.283f*grain(.813f*p);
    float flake=grain(dabs*(float2)(1.081f,1.496f));
    float pore=grain(dabs.yx*(float2)(1.271f,.977f));
    float dry=.077f*flake+.083f*pore+.106f*(max(flake,pore)-.119f);
#ifdef FULL_FRAME
    dry*=.519f;
#endif
    float contact=(.78f+.315f*smoothstep(.12f,.41f,sample.x));
    float fill=mix(.203f+.147f*smoothstep(.034f,.201f,length(wide)),.733f,textile);
    raw+=(1.f-.564f*skin-.172f*accent-.597f*rawcloth-.378f*material.z-.389f*hat)*dry*contact*(.245f*inverse+sample.w*fill)*(.286f+.714f*smoothstep(1.f,2.f,scale));
    raw += clamp(.066f*high+.081f*wide,-.067f,.062f)*sample.w*(1.f-.279f*skin);
    // Flake white and rose madder collect in the same paper
    // hollows at the original scale, whatever the size of print.
    float2 fleck=turn(p+.46f*grain(.281f*p),-.523f);
    float rough=grain(fleck*(float2)(1.264f,.976f))+.67f*grain(fleck.yx*(float2)(1.36f,1.07f));
    float stipple=grain(turn(p+.34f*grain(.23f*p),.712f)*(float2)(.71f,.63f));
    float raise=smoothstep(.24f,.61f,rough+.44f*stipple);
    float point=grain(turn(p+.46f*grain(.19f*p),-.379f)*(float2)(.348f,.603f));
    float fresh=.047f*rough+.019f*stipple+.022f*(raise-.137f)+.029f*point;
#ifdef FULL_FRAME
    fresh*=.606f;
#endif
    raw+=(.245f*skin+.553f*accent*(1.f-.79f*smoothstep(.589f,1.f,accent))+.448f*hat)*fresh*(float3)(1.f,.931f,.836f)*(.786f+.39f*smoothstep(1.f,3.f,scale));
    // A lighter film catches on the edge of a closed mouth, lids and
    // individual curls. Keep isolated specular glints from blooming.
    float curl = material.z*smoothstep(.235f,.685f,sample.x);
    float loaded = accent*(1.f-.73f*smoothstep(.072f,.49f,length(high)));
    float ridge = (.043f*skin+.254f*loaded*(1.f-smoothstep(.584f,.944f,accent))+.124f*curl);
    raw+=ridge*clamp(high,-.123f,.118f);
    float edgeink=accent*smoothstep(.624f,1.f,accent);
    raw+=edgeink*(.177f*clamp(high,-.087f,.074f)+.037f*clamp(wide,-.12f,.159f));
    raw+=.081f*curl*clamp(wide,-.171f,.143f);
    // The finest brush lifts the rim of the eyelid, the wet vermilion
    // and the edge of the brow. Suppress halos on sharper silhouettes
    // and keep the two pinpricks of reflected light at their own level.
    float pointload=.081f+.159f*smoothstep(.121f,.423f,accent)
                    +.147f*smoothstep(.356f,.855f,accent);
    float etched=.94f-.862f*smoothstep(.082f,.212f,length(high));
    float3 printed=clamp(high*pointload,-.048f,.045f);
    raw+=skin*etched*printed;
    float soft=1.f-smoothstep(.048f,.159f,length(high));
    raw+=skin*(.003f+.008f*accent)*soft*rough*(float3)(1.f,.921f,.784f);
    raw+=rawcloth*.063f*clamp(high,-.174f,.184f);
    raw+=fabric.y*(.016f*(.51f*rough+.516f*stipple));
    float3 ink=sample.xyz+.325f*high+.046f*wide;
    raw=mix(raw,ink,.293f*fabric.z*smoothstep(.163f,.921f,sample.w));
    float2 drift = (float2)(grain(p*.014f),grain(p.yx*.012f))*29.f;
    float2 uv = clamp(xy+drift*scale,.5f,convert_float2(@src.res)-2.f);
    float trace = fabs(@src.bufferSample(brush_tap(clamp(uv+dx,1.51f,convert_float2(@src.res)-1.51f))).w-@src.bufferSample(brush_tap(clamp(uv-dx,1.51f,convert_float2(@src.res)-1.51f))).w)
                + fabs(@src.bufferSample(brush_tap(clamp(uv+dy,1.51f,convert_float2(@src.res)-1.51f))).w-@src.bufferSample(brush_tap(clamp(uv-dy,1.51f,convert_float2(@src.res)-1.51f))).w);
    raw -= .105f*trace*inverse*smoothstep(-.1f,.39f,scrape+h);
    // A broken chestnut midtone and a warm shoulder in the highlights.
    // Keep a little cadmium orange in reflected gold as the channels
    // approach paper white and would otherwise clip individually.
    float hairink=smoothstep(.12f,.95f,material.z);
    float3 curlpaint=raw;
    float depth=smoothstep(.029f,.16f,raw.y);
    float reflect=smoothstep(.626f,.989f,raw.y);
    float fire=smoothstep(.151f,.371f,raw.y)*(1.f-smoothstep(.363f,.656f,raw.y));
    curlpaint+=(float3)(.033f,.031f,.015f)*fire+(float3)(.003f,.013f,.009f)*(1.f-depth);
    curlpaint+=(float3)(-.033f,-.039f,.016f)*reflect;
    float lit=smoothstep(.513f,.91f,raw.y);
    float3 chrome=(float3)(.961f,.827f,.639f)+.36f*(luminance_of(raw)-.84f);
    curlpaint=mix(curlpaint,chrome,.56f*lit);
    curlpaint.y=fmin(curlpaint.y,curlpaint.x-.042f*lit);
    raw=mix(raw,curlpaint,hairink);
    raw=mix(raw,raw+(float3)(-.009f,.019f,.062f),fabric.y*smoothstep(.67f,.862f,raw.y));
    // Raised paint on the side of an edge. Use local gradients for
    // the light and shadow halves so neither develops a pale outline.
    float florid=smoothstep(.123f,.223f,raw.x-raw.y)*(1.f-smoothstep(.279f,.43f,raw.y));
    float3 localedge=high-.231f*wide;
    float weightAt=.252f*material.z+.243f*hat+ .159f*accent+.104f*skin*florid
             +.051f*fabric.x+.231f*fabric.y+.211f*fabric.z;
#ifdef FULL_FRAME
    // A high frequency mark on a moving curl is not necessarily a glint.
    // Read the light under the brush with a wider aperture, so the ink
    // in the shadow of the brim stays together as the head turns.
    float glint=smoothstep(.128f,.526f,luminance_of(sample.xyz-.79f*wide));
    weightAt*=1.f-.69f*material.z*(1.f-glint);
#endif
    raw+=clamp(localedge,-.106f,.148f)*weightAt;
    float2 dab=turn(p+2.413f*grain(p*.116f),.679f);
    float score=grain(dab*(float2)(.214f,.655f)+.26f*grain(.452f*dab));
    float toothmark=score-grain((dab+(float2)(.1f,.886f))*(float2)(.214f,.655f)+.26f*grain(.452f*dab));
    float pebble=smoothstep(.214f,.56f,toothmark+score*.236f);
    raw+=(.052f*toothmark+.12f*(pebble-.116f))*(.103f*skin-.032f*accent+.292f*hat+.081f*fabric.x+.128f*fabric.y)*(float3)(1.f,.954f,.871f);
    // Pick up short lozenges of raw sienna on the wool. Change the
    // angle of the stroke at intervals to break up the diagonal repeat.
    float2 rust=turn(p+.486f*grain(p*.275f),.824f);
    float2 goldspot=rust*(float2)(.435f,.312f)+.21f*grain(rust*.424f);
    float glintwool=grain(goldspot)+.577f*grain(rust.yx*.75f);
    float patch=smoothstep(.211f,.497f,glintwool);
    float hard=grain((rust+.61f*grain(p*.131f))*(float2)(.461f,.748f));
    float lightfleck=smoothstep(.08f,.376f,hard+.076f*glintwool);
    float3 glow=(float3)(.254f,.181f,.103f)*(patch-.112f)+
        (float3)(.136f,.101f,.062f)*(lightfleck-.184f);
    raw+=fabric.x*(glow*(.734f+.481f*grain(p*.053f))+(float3)(.019f,.002f,-.012f));
    // Lay an oblique hatch, breaking the long strokes with the
    // shadow and the opposite pass. Keep it out of the shiny silk.
    float2 crosswool=turn(sheet,-.881f);
    float loom=grain(crosswool*(float2)(.128f,.43f))-.217f*grain(rust*.674f);
    float line=smoothstep(.128f,.433f,loom);
    float scratch=grain((rust+.43f*grain(.114f*p))*(float2)(.066f,.646f));
    float burn=smoothstep(.08f,.461f,scratch-.179f*line);
    float pressure=.672f+.515f*grain(rust*.073f)+.939f*grain(p*.029f);
    float3 impasto=(float3)(.128f,.084f,.048f)*(line-.231f)
                  -(float3)(.146f,.124f,.119f)*(burn-.176f);
    float pad=smoothstep(.233f,.568f,sample.y);
    float3 straw=(float3)(.063f,.039f,.025f)*(pad+1.16f*line*pad);
    float slender=grain(rust*(float2)(.036f,.643f));
    float pencil=smoothstep(.128f,.343f,slender+.33f*pressure-.29f);
    float sumi=burn*(1.f+.117f*pencil)-.233f;
    float3 dash=(float3)(.071f,.064f,.054f)*(pencil-.188f)
               -(float3)(.049f,.026f,.011f)*sumi;
    raw+=fabric.x*(.721f*impasto*pressure+1.041f*straw+.854f*dash);
    raw+=fabric.z*((float3)(.014f,.012f,.01f)+.073f*smoothstep(.222f,.43f,sample.y));
    // Saturation in the rim light can send red to the shoulder of
    // the curve before green. Roll off all channels toward flake white.
    float flare=smoothstep(.699f,.912f,luminance_of(raw));
    float3 silkwhite=(float3)(.911f,.793f,.681f)+.57f*(luminance_of(raw)-.798f);
    raw=mix(raw,silkwhite,flare*(fabric.y*.917f+fabric.x*.635f));
    // Compress only the broad stripe of reflected light. Warm strands
    // retain colour even when the red channel approaches paper white.
    float sky=material.z*smoothstep(.726f,.906f,luminance_of(raw));
    raw-=sky*(float3)(.008f,.026f,.049f);
    // Wet light on the raised linen, broken at the shoulder. Retain
    // the darker dry drag across the wool. Silk takes very little grain.
    float2 starch=turn(p+1.03f*grain(p*.188f),.502f);
    float ridges=grain(starch*(float2)(.079f,1.11f));
    float cuts=grain(starch*(float2)(.19f,.611f))+.52f*grain(starch*.056f);
    float pop=(smoothstep(.324f,.712f,ridges+.672f*cuts)-.128f)
              *smoothstep(.191f,.539f,luminance_of(raw));
    raw+=fabric.y*((float3)(.159f,.143f,.124f)*pop + .018f*cuts);
    raw+=fabric.z*((float3)(.024f,.016f,.013f)*ridges+
             (float3)(.014f,.009f,.005f)*cuts);
    // Pick up a little colour from the neighbour of a sharp edge
    // without eroding the two pinpricks of reflected light.
    float ramp=smoothstep(.068f,.224f,length(high))*(1.f-smoothstep(.52f,.72f,luminance_of(raw)));
    raw-=skin*(.236f-.084f*accent)*ramp*high;
    raw+=skin*.118f*accent*clamp(high-.319f*wide,-.054f,.059f);
    // Where the brush resolves into a single hair or a lash, restore
    // the line left by the nib. Limit one-sided contrast at the lid,
    // including the eye reflections and light edges of the linen.
    float weave_edge = fabric.y*smoothstep(.125f,.642f,raw.y);
    float bite = accent*smoothstep(.227f,.686f,accent);
    float dark = 1.f-smoothstep(.21f,.454f,raw.y);
    float depth_hold = 1.f-.84f*smoothstep(.084f,.238f,length(high));
    float dryline = depth_hold*bite*(.029f+.067f*dark);
    float3 ink_wisp = high-.116f*wide;
    raw+=dryline*clamp(ink_wisp,-.065f,.085f);
    raw+=weave_edge*(.164f*clamp(ink_wisp,-.104f,.136f)
                    +.022f*cuts+.009f*ridges);
    // On a shadowed lock let small parallel marks group into a
    // broader stroke. Keep the isolated points of sunlight sharp.
    float3 linework=high-.254f*wide;
    float load=smoothstep(.083f,.236f,length(high));
#ifdef FULL_FRAME
    load*=1.f-.85f*material.z*(1.f-glint);
#endif
    raw-=material.z*(1.f-load)*(.079f*high+.024f*wide);
    raw+=material.z*load*.254f*clamp(linework,-.159f,.186f);
    raw-=hat*(.116f*high+.033f*wide)*(1.f-load);
    // A drier sable on the eye than on the vermilion. Detail
    // travels with the lid and globe as the head turns.
    float sable=accent*(1.f-.77f*smoothstep(.53f,.956f,accent));
    raw+=sable*(.106f*clamp(high,-.061f,.068f)+.068f*clamp(wide,-.09f,.091f));
    // Preserve the two pinpoint reflections, rolling off the dark
    // outline where the curved glass meets the side of the white.
    float meniscus=smoothstep(.76f,.989f,accent)*(1.f-smoothstep(.31f,.52f,raw.y));
    raw-=meniscus*(.359f*clamp(high,-.174f,.156f)+.073f*clamp(wide,-.131f,.165f));
    // Resolve the dry tip on individual umber hairs without deepening
    // the dark outline of the iris. A cooler half-tone rounds the base
    // of the incisor. The nostril rolls more softly into its warm sill.
    float3 marks = @edges;
    float3 nib_response = clamp(high-.136f*wide,-.078f,.066f);
    raw+=marks.x*(.492f*nib_response-.006f*(float3)(.89f,1.f,1.09f));
    float wetedge=smoothstep(.039f,.187f,luminance_of(high));
    float3 enamel=.158f*wetedge*nib_response-.131f*clamp(wide,-.202f,.178f);
    raw+=marks.y*(enamel+.004f*(float3)(.654f,1.f,.681f));
    // Fine vermilion takes a glaze in the hollows of the weave.
    float redlip=smoothstep(.156f,.296f,raw.x-raw.y)*(1.f-smoothstep(.298f,.441f,raw.y));
    raw-=redlip*skin*(.204f*clamp(high,-.087f,.092f)+.068f*clamp(wide,-.097f,.106f)
                     +(float3)(-.006f,.004f,.008f));
    raw-=marks.z*(.331f*clamp(high,-.25f,.24f)+.052f*clamp(wide,-.21f,.24f));
    // Slack fibres scatter the highlights on the necktie. A few
    // flecks sit on the brightest thread of the plain weave.
    float nap=grain((rust+.413f*grain(p*.16f))*(float2)(.254f,.531f));
    float quill=smoothstep(.216f,.56f,nap+.421f*cuts+.361f*hard);
    float scatter=smoothstep(.291f,.679f,nap+rough*.487f);
    raw+=fabric.z*(.033f*fresh+.039f*nap+.019f*rough+.019f*hard+
            (float3)(.074f,.064f,.046f)*(quill-.101f)+
            (float3)(.081f,.067f,.055f)*(scatter-.064f));
    // Let raised threads pick out both edges of a linen fold.
    raw+=fabric.y*(.058f*toothmark+.046f*(raise-.111f)+.07f*linework+.154f*load*clamp(high,-.158f,.133f));
    // Sunlit glints lie on the ridges of wool and the peaks of
    // dyed silk. A dry tip leaves narrow flecks in the darkest folds.
    float brokenlight=smoothstep(.357f,.617f,glintwool+.323f*hard+.14f*cuts);
    float2 accents=turn(rust+grain(p*.26f),.314f);
    float loose=grain(accents*(float2)(.206f,.586f))+.278f*grain(p*.491f);
    float spark=smoothstep(.291f,.611f,loose+.253f*glintwool);
    float setback=1.f-smoothstep(.139f,.254f,sample.y);
    float thickpaint=smoothstep(.051f,.258f,luminance_of(high)+.123f*glintwool);
    float clump=.132f*brokenlight+.159f*spark+.107f*thickpaint;
    raw+=fabric.x*((float3)(.933f,.748f,.503f)*(clump-.009f)
            +.497f*fmax(.164f-raw.y,0.f)*(.836f+.164f*setback));
    float finegrain=smoothstep(.179f,.461f,luminance_of(wide)+.314f*loose);
    raw+=fabric.z*(float3)(1.f,.848f,.704f)*(.071f*finegrain+.094f*smoothstep(.342f,.553f,loose));
    float glancing=.631f*material.z*(1.f-smoothstep(.343f,.594f,sample.y));
#ifdef FULL_FRAME
    glancing*=glint;
#endif
    raw+=glancing*(.042f*clamp(high,-.146f,.224f)+
            (float3)(.118f,.087f,.052f)*smoothstep(.075f,.221f,luminance_of(high)));
    // Draw a soft return from the eyelid through the fine outer lashes.
    // Follow antialiased fibre coverage. Brows top out at .19 and the
    // narrowest dark accents must never grow into the eye reflections.
    float2 quiver = 0.81f*dx;
    float2 wiggle = quiver.yx;
    float2 stop = convert_float2(@src.res)-1.51f;
    float4 nearby = (float4)(
         @edges.bufferSample(brush_tap(clamp(xy+quiver,1.51f,stop))).x,
         @edges.bufferSample(brush_tap(clamp(xy-quiver,1.51f,stop))).x,
         @edges.bufferSample(brush_tap(clamp(xy+wiggle,1.51f,stop))).x,
         @edges.bufferSample(brush_tap(clamp(xy-wiggle,1.51f,stop))).x);
    float shade = dot(fmax(nearby-.191f,0.f),(float4)(.309f));
    float taper = smoothstep(.194f,.63f,marks.x);
    float diffuse = smoothstep(.034f,.32f,shade+.16f*taper);
    float raisedLash = taper*(1.f-.837f*smoothstep(.18f,.731f,shade));
    raw+=raisedLash*(float3)(.024f,.017f,.012f)+taper*(float3)(.012f,.007f,.003f);
    raw-=diffuse*.096f*clamp(high,-.139f,.159f)+taper*.293f*nib_response;
    raw-=diffuse*(1.f-taper)*.012f;
    @dst.set((float4)(clamp(raw,0.f,1.f),1.f));
}
