// SPDX-License-Identifier: MIT
// L'heure bleue. The actor crosses the lamps, with the rain behind her.
// Expose the entire street behind the silhouette before closing the iris.
import * as T from 'three';

export function trackingLens(renderer,{actor,room,rain}){
  if(!renderer.extensions.has('EXT_color_buffer_float'))return null;
  const size=new T.Vector2();
  function layer(){
    return new T.WebGLRenderTarget(1,1,{
      type:T.HalfFloatType,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter,
      samples:Math.min(4,renderer.capabilities.maxSamples),
      depthTexture:new T.DepthTexture(1,1)
    });
  }
  const figure=layer(),street=layer();
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,3,-1,0,-1,3,0],3));
  const uniforms={
    figure:{value:figure.texture},actorZ:{value:figure.depthTexture},
    street:{value:street.texture},streetZ:{value:street.depthTexture},
    size:{value:size},focus:{value:1},radius:{value:0},clip:{value:new T.Vector2()}
  };
  const glass=new T.ShaderMaterial({
    uniforms,depthTest:false,depthWrite:false,
    vertexShader:`
      varying vec2 st;
      void main(){
        st=position.xy*.5+.5;
        gl_Position=vec4(position,1.);
      }`,
    fragmentShader:`
      uniform sampler2D figure,street,actorZ,streetZ;
      uniform vec2 size,clip;
      uniform float focus,radius;
      varying vec2 st;
      const mat2 turn=mat2(-.737369,.675490,-.675490,-.737369);

      float blur(sampler2D layer,vec2 uv){
        float z=2.*textureLod(layer,uv,0.).r-1.;
        float inverseMetres=(z+clip.x)/clip.y;
        return min(48.,abs(radius*(1.-focus*inverseMetres)));
      }

      vec4 disk(sampler2D image,float reach){
        vec4 sum=vec4(0.);
        if(reach<.55){
          sum=textureLod(image,st,0.);
        }else{
          // Keep sample density proportional to area. The mip footprint
          // fills the gaps on broad highlights without a sharp centre tap.
          float level=max(0.,log2(reach*.39));
          vec2 dir=vec2(1.,0.);
          for(int i=0;i<48;i++){
            dir=turn*dir;
            float r=reach*sqrt((float(i)+.5)/48.);
            sum+=textureLod(image,st+dir*r/size,level);
          }
          sum/=48.;
        }
        return sum;
      }

      void main(){
        vec4 fg=textureLod(figure,st,.38);
        if(fg.a>0.){
          float coc=blur(actorZ,st);
          // A partially covered pixel may resolve to the clear depth.
          // Keep that MSAA coverage at flyaways and along the coat edge.
          if(coc>.55 && fg.a>.98)fg=mix(fg,disk(figure,coc),smoothstep(.55,1.3,coc));
        }
        vec3 result=fg.rgb;
        if(fg.a<1.){
          float coc=blur(streetZ,st);
          // Average over the aperture at abrupt depth changes in the
          // street. A tiny light should not cut its own silhouette out
          // of the larger disk on the wall beyond.
          vec2 dir=vec2(1.,0.);
          float mean=0.;
          for(int i=0;i<9;i++){
            dir=turn*dir;
            mean+=blur(streetZ,st+dir*sqrt((float(i)+.5)/9.)*coc/size);
          }
          vec3 bg=disk(street,mix(coc,mean/9.,smoothstep(1.,6.,coc)*.84)).rgb;
          result+=(1.-fg.a)*bg;
        }
        gl_FragColor=vec4(result,1.);
        #include <colorspace_fragment>
      }`
  });
  const screen=new T.Mesh(geometry,glass);
  screen.frustumCulled=false;
  const ortho=new T.OrthographicCamera(-1,1,1,-1,0,1);

  return function expose(scene,camera,row){
    renderer.getDrawingBufferSize(size);
    figure.setSize(size.x,size.y);
    street.setSize(size.x,size.y);
    const p=camera.projectionMatrix.elements;
    const focal=row.mm*.001;
    // The thin-lens circle of confusion has diameter f² |1−s/z| / (N(s−f)).
    // Horizontal sensor width is 2f / P00. Convert its radius to pixels.
    uniforms.radius.value=size.x*p[0]*focal/(4*row.stop*(row.focus-focal));
    uniforms.focus.value=row.focus;
    uniforms.clip.value.set(p[10],p[14]);
    const sky=scene.background;
    // The figure alone casts the moving shadow. Render it first with
    // transparent black, then let the set receive the same shadow map.
    try{
      room.visible=rain.visible=false;
      scene.background=null;
      renderer.setRenderTarget(figure);
      renderer.render(scene,camera);
      actor.visible=false;
      room.visible=rain.visible=true;
      scene.background=sky;
      renderer.setRenderTarget(street);
      renderer.render(scene,camera);
    }finally{
      actor.visible=room.visible=rain.visible=true;
      scene.background=sky;
      renderer.setRenderTarget(null);
    }
    renderer.render(screen,ortho);
  };
}
